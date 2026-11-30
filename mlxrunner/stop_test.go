package mlxrunner

import (
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	sampler "github.com/ollama/ollama/mlxrunner/sample"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

// wordTokenizer returns a tokenizer whose token i decodes to words[i]. Each
// byte is stored as the rune of the same value, which byte-level BPE decodes
// back to that byte.
func wordTokenizer(t fatalTester, words []string) *tokenizer.Tokenizer {
	vocab := make(map[string]int32, len(words))
	for i, w := range words {
		var runes []rune
		for _, b := range []byte(w) {
			runes = append(runes, rune(b))
		}
		vocab[string(runes)] = int32(i)
	}
	return loadTestTokenizer(t, vocab, nil)
}

func sampledTokens(ids ...int32) []sampler.Result {
	results := make([]sampler.Result, len(ids))
	for i, id := range ids {
		results[i] = sampler.Result{Token: mlx.FromValues([]int32{id}, 1), Logprob: mlx.FromValues([]float32{-1}, 1, 1)}
	}
	return results
}

func TestDetokenizerStops(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		for _, tc := range []struct {
			name    string
			stops   []string
			chunks  []string
			want    string
			stopped bool
		}{
			{name: "no stops", chunks: []string{"a", "b"}, want: "ab"},
			{name: "empty stop ignored", stops: []string{""}, chunks: []string{"a", "b"}, want: "ab"},
			{name: "within one chunk", stops: []string{"5"}, chunks: []string{"1, 2, ", "3, 4, 5, 6"}, want: "1, 2, 3, 4, ", stopped: true},
			{name: "split across chunks", stops: []string{"END"}, chunks: []string{"ok E", "N", "D more"}, want: "ok ", stopped: true},
			{name: "near miss released", stops: []string{"END"}, chunks: []string{"ok EN", "ough"}, want: "ok ENough"},
			{name: "earliest of several", stops: []string{"world", "lo w"}, chunks: []string{"hello", " world"}, want: "hel", stopped: true},
			{name: "repeated prefix", stops: []string{"aab"}, chunks: []string{"a", "a", "a", "b"}, want: "a", stopped: true},
			{name: "stop in a split rune", stops: []string{"é!"}, chunks: []string{"caf", "\xc3", "\xa9", "!"}, want: "caf", stopped: true},
		} {
			words := slices.Compact(slices.Sorted(slices.Values(tc.chunks)))
			d := detokenizer{tokenizer: wordTokenizer(t, words), stops: tc.stops}
			var got strings.Builder
			stopped := false
			for _, c := range tc.chunks {
				var out CompletionResponse
				out, stopped = d.detokenize(sampledTokens(int32(slices.Index(words, c)))[0])
				got.WriteString(out.Content)
				if stopped {
					break
				}
			}
			got.WriteString(d.flush().Content)
			if got.String() != tc.want || stopped != tc.stopped {
				t.Errorf("%s: got %q stopped=%t, want %q stopped=%t", tc.name, got.String(), stopped, tc.want, tc.stopped)
			}
		}

		// A held token's logprob waits for its text.
		d := detokenizer{tokenizer: wordTokenizer(t, []string{"a", "S", "x"}), stops: []string{"STOP"}, wantLogprobs: true}
		var counts []int
		for _, res := range sampledTokens(0, 1, 2) {
			out, _ := d.detokenize(res)
			counts = append(counts, len(out.Logprobs))
		}
		if !slices.Equal(counts, []int{1, 0, 2}) {
			t.Errorf("logprobs per step = %v, want [1 0 2]", counts)
		}
	})
}

// TestGenerationOutputStops runs one decode step through the runner's output
// with the digit tokenizer, whose token n decodes to "n" and whose EOS is 7.
func TestGenerationOutputStops(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		r := &Runner{Tokenizer: newTestTokenizer(t, []int32{7})}
		for _, tc := range []struct {
			name      string
			stop      string
			limit     int
			ids       []int32
			want      string
			reason    int
			generated int
		}{
			{name: "stop", stop: "34", limit: 10, ids: []int32{1, 2, 3, 4, 5, 6}, want: "12", reason: 0, generated: 4},
			{name: "stop before EOS", stop: "23", limit: 10, ids: []int32{1, 2, 3, 4, 7, 5}, want: "1", reason: 0, generated: 3},
			{name: "stop on the limit token", stop: "34", limit: 4, ids: []int32{1, 2, 3, 4, 5}, want: "12", reason: 0, generated: 4},
			{name: "partial flushed at EOS", stop: "45", limit: 10, ids: []int32{1, 2, 3, 4, 7}, want: "1234", reason: 0, generated: 4},
		} {
			opts := api.Options{Stop: []string{tc.stop}}
			opts.NumPredict = tc.limit
			o := newGenerationOutput(r, request{CompletionRequest: CompletionRequest{Options: opts}}, &cacheSession{}, 0)
			responses, done := o.consume(sampledTokens(tc.ids...))
			var got strings.Builder
			for _, resp := range responses {
				got.WriteString(resp.Content)
			}
			final := o.finish()
			if !done || got.String() != tc.want || final.DoneReason != tc.reason || final.EvalCount != tc.generated {
				t.Errorf("%s: got %q done=%t reason=%d eval=%d, want %q reason=%d eval=%d",
					tc.name, got.String(), done, final.DoneReason, final.EvalCount, tc.want, tc.reason, tc.generated)
			}
		}
	})
}
