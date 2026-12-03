//go:build !windows

package llm

import "errors"

// AddRunnerToJob is a no-op on platforms without Windows Job Objects.
func AddRunnerToJob(int) error {
	return nil
}

// TrimRunnerWorkingSet is unsupported on other platforms, where llama.cpp
// already unmaps the parts of a model file that only the GPU uses.
func TrimRunnerWorkingSet(int) error {
	return errors.ErrUnsupported
}
