//go:build !windows && !linux

package discover

import "github.com/ollama/ollama/ml"

// firmwareCarveOut is not detected on this platform.
func firmwareCarveOut(ml.DeviceInfo) uint64 {
	return 0
}
