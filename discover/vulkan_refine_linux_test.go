package discover

import (
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/ollama/ollama/ml"
)

func TestLinuxVRAMTotal(t *testing.T) {
	const pciID = "0000:c5:00.0"

	tests := []struct {
		name      string
		driver    string
		vramTotal uint64
		device    ml.DeviceInfo
		want      uint64
	}{
		{
			name:      "amdgpu apu",
			driver:    amdGPUDriverName,
			vramTotal: 96 << 30,
			device:    ml.DeviceInfo{PCIID: pciID},
			want:      96 << 30,
		},
		{
			name:      "pci id case is normalized",
			driver:    amdGPUDriverName,
			vramTotal: 512 << 20,
			device:    ml.DeviceInfo{PCIID: "0000:C5:00.0"},
			want:      512 << 20,
		},
		{
			name:      "other driver",
			driver:    "i915",
			vramTotal: 1 << 30,
			device:    ml.DeviceInfo{PCIID: pciID},
			want:      0,
		},
		{
			name:      "unknown pci id",
			driver:    amdGPUDriverName,
			vramTotal: 96 << 30,
			want:      0,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			pciDevicesPath := t.TempDir()
			deviceDir := filepath.Join(pciDevicesPath, pciID)
			if err := os.MkdirAll(deviceDir, 0o755); err != nil {
				t.Fatal(err)
			}
			writeFakeSysfsFile(t, deviceDir, sysfsDriverFile, tt.driver+"\n")
			writeFakeSysfsFile(t, deviceDir, sysfsVRAMTotalFile, strconv.FormatUint(tt.vramTotal, 10)+"\n")

			if got := linuxVRAMTotal(tt.device, pciDevicesPath); got != tt.want {
				t.Fatalf("vram total = %d, want %d", got, tt.want)
			}
		})
	}
}
