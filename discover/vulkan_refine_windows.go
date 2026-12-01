package discover

import (
	"fmt"
	"unsafe"

	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
)

const (
	vkSuccess                           = 0
	vkStructureTypeInstanceCreateInfo   = 1
	vkPhysicalDeviceTypeIntegratedGPU   = 1
	vkMaxPhysicalDeviceNameSize         = 256
	vkPhysicalDevicePropertiesByteCount = 4096
	vkMaxMemoryTypes                    = 32
	vkMaxMemoryHeaps                    = 16
	vkMemoryHeapDeviceLocalBit          = 0x1

	vkGetPhysicalDeviceMemoryPropertiesName = "vkGetPhysicalDeviceMemoryProperties"
	getPhysicallyInstalledSystemMemoryName  = "GetPhysicallyInstalledSystemMemory"
)

type vkInstanceCreateInfo struct {
	SType                   uint32
	PNext                   uintptr
	Flags                   uint32
	PApplicationInfo        uintptr
	EnabledLayerCount       uint32
	PpEnabledLayerNames     uintptr
	EnabledExtensionCount   uint32
	PpEnabledExtensionNames uintptr
}

type vkMemoryType struct {
	PropertyFlags uint32
	HeapIndex     uint32
}

type vkMemoryHeap struct {
	Size  uint64
	Flags uint32
}

type vkPhysicalDeviceMemoryProperties struct {
	MemoryTypeCount uint32
	MemoryTypes     [vkMaxMemoryTypes]vkMemoryType
	MemoryHeapCount uint32
	MemoryHeaps     [vkMaxMemoryHeaps]vkMemoryHeap
}

var getPhysicallyInstalledSystemMemoryProc = k32.NewProc(getPhysicallyInstalledSystemMemoryName)

func init() {
	probeLlamaServerVulkanDevices = windowsVulkanPhysicalDevices
}

// firmwareCarveOut returns the part of an integrated GPU's device-local Vulkan
// memory that Windows cannot use.
func firmwareCarveOut(device ml.DeviceInfo) uint64 {
	probed, err := windowsVulkanPhysicalDevices(device.LibraryPath)
	if err != nil {
		return 0
	}
	return deviceLocalCarveOut(device, probed, hiddenSystemMemory())
}

// hiddenSystemMemory returns installed memory that Windows cannot use.
func hiddenSystemMemory() uint64 {
	var installedKB uint64
	if r, _, _ := getPhysicallyInstalledSystemMemoryProc.Call(uintptr(unsafe.Pointer(&installedKB))); r == 0 {
		return 0
	}
	installed := installedKB * format.KibiByte
	mem, err := GetCPUMem()
	if err != nil || installed <= mem.TotalMemory {
		return 0
	}
	return installed - mem.TotalMemory
}

func windowsVulkanPhysicalDevices(libDirs []string) ([]vulkanPhysicalDevice, error) {
	vulkanPath, err := llm.WindowsVulkanRuntimeDLLPath(libDirs)
	if err != nil {
		return nil, err
	}
	vulkanDLL, err := loadDLLFromPath(vulkanPath)
	if err != nil {
		return nil, err
	}
	vkCreateInstanceProc, err := findProc(vulkanDLL, "vkCreateInstance")
	if err != nil {
		return nil, fmt.Errorf("vkCreateInstance unavailable: %w", err)
	}
	vkDestroyInstanceProc, err := findProc(vulkanDLL, "vkDestroyInstance")
	if err != nil {
		return nil, fmt.Errorf("vkDestroyInstance unavailable: %w", err)
	}
	vkEnumeratePhysicalDevices, err := findProc(vulkanDLL, "vkEnumeratePhysicalDevices")
	if err != nil {
		return nil, fmt.Errorf("vkEnumeratePhysicalDevices unavailable: %w", err)
	}
	vkGetPhysicalDeviceProperties, err := findProc(vulkanDLL, "vkGetPhysicalDeviceProperties")
	if err != nil {
		return nil, fmt.Errorf("vkGetPhysicalDeviceProperties unavailable: %w", err)
	}
	vkGetPhysicalDeviceMemoryProperties, err := findProc(vulkanDLL, vkGetPhysicalDeviceMemoryPropertiesName)
	if err != nil {
		return nil, fmt.Errorf("%s unavailable: %w", vkGetPhysicalDeviceMemoryPropertiesName, err)
	}

	createInfo := vkInstanceCreateInfo{SType: vkStructureTypeInstanceCreateInfo}
	var instance uintptr
	result, _, callErr := vkCreateInstanceProc.Call(
		uintptr(unsafe.Pointer(&createInfo)),
		0,
		uintptr(unsafe.Pointer(&instance)),
	)
	if result != vkSuccess {
		return nil, fmt.Errorf("vkCreateInstance failed: result=%d error=%w", result, callErr)
	}
	defer vkDestroyInstanceProc.Call(instance, 0)

	var count uint32
	result, _, callErr = vkEnumeratePhysicalDevices.Call(
		instance,
		uintptr(unsafe.Pointer(&count)),
		0,
	)
	if result != vkSuccess {
		return nil, fmt.Errorf("vkEnumeratePhysicalDevices count failed: result=%d error=%w", result, callErr)
	}
	if count == 0 {
		return nil, nil
	}

	physicalDevices := make([]uintptr, int(count))
	result, _, callErr = vkEnumeratePhysicalDevices.Call(
		instance,
		uintptr(unsafe.Pointer(&count)),
		uintptr(unsafe.Pointer(&physicalDevices[0])),
	)
	if result != vkSuccess {
		return nil, fmt.Errorf("vkEnumeratePhysicalDevices failed: result=%d error=%w", result, callErr)
	}

	devices := make([]vulkanPhysicalDevice, 0, count)
	for _, physicalDevice := range physicalDevices[:int(count)] {
		properties := make([]byte, vkPhysicalDevicePropertiesByteCount)
		vkGetPhysicalDeviceProperties.Call(
			physicalDevice,
			uintptr(unsafe.Pointer(&properties[0])),
		)
		deviceType := *(*uint32)(unsafe.Pointer(&properties[16]))
		deviceNameBytes := properties[20 : 20+vkMaxPhysicalDeviceNameSize]

		var memoryProperties vkPhysicalDeviceMemoryProperties
		vkGetPhysicalDeviceMemoryProperties.Call(
			physicalDevice,
			uintptr(unsafe.Pointer(&memoryProperties)),
		)

		devices = append(devices, vulkanPhysicalDevice{
			Name:              nulTerminatedString(deviceNameBytes),
			Integrated:        deviceType == vkPhysicalDeviceTypeIntegratedGPU,
			DeviceLocalMemory: deviceLocalHeapSize(memoryProperties),
		})
	}

	return devices, nil
}

func deviceLocalHeapSize(properties vkPhysicalDeviceMemoryProperties) uint64 {
	var size uint64
	for _, heap := range properties.MemoryHeaps[:min(properties.MemoryHeapCount, vkMaxMemoryHeaps)] {
		if heap.Flags&vkMemoryHeapDeviceLocalBit != 0 {
			size += heap.Size
		}
	}
	return size
}

func nulTerminatedString(data []byte) string {
	for i, b := range data {
		if b == 0 {
			return string(data[:i])
		}
	}
	return string(data)
}
