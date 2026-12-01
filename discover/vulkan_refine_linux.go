package discover

import (
	"path/filepath"
	"strings"

	"github.com/ollama/ollama/ml"
)

const (
	linuxPCIDevicesPath = "/sys/bus/pci/devices"
	sysfsDriverFile     = "driver"
	sysfsVRAMTotalFile  = "mem_info_vram_total"
	amdGPUDriverName    = "amdgpu"
)

// firmwareCarveOut returns an integrated GPU's VRAM size. On an AMD APU, VRAM
// is the memory firmware reserves for the GPU, and Linux leaves it out of
// system memory.
func firmwareCarveOut(device ml.DeviceInfo) uint64 {
	return linuxVRAMTotal(device, linuxPCIDevicesPath)
}

// linuxVRAMTotal reads the device's VRAM size from its PCI device directory
// under pciDevicesPath, which tests point at a fake sysfs.
func linuxVRAMTotal(device ml.DeviceInfo, pciDevicesPath string) uint64 {
	if device.PCIID == "" {
		return 0
	}

	devicePath := filepath.Join(pciDevicesPath, strings.ToLower(device.PCIID))
	driver, err := readSysfsDriverName(filepath.Join(devicePath, sysfsDriverFile))
	if err != nil || driver != amdGPUDriverName {
		return 0
	}
	vramTotal, err := readSysfsUint(filepath.Join(devicePath, sysfsVRAMTotalFile))
	if err != nil {
		return 0
	}
	return vramTotal
}
