// vulkan_init.rs — Shared Vulkan device feature selection & headless compute setup

use std::sync::Arc;
use vulkano::{
    VulkanLibrary,
    device::{
        Device, DeviceCreateInfo, DeviceExtensions, DeviceFeatures, Queue, QueueCreateInfo,
        QueueFlags,
        physical::{PhysicalDevice, PhysicalDeviceType},
    },
    instance::{Instance, InstanceCreateFlags, InstanceCreateInfo},
    memory::allocator::StandardMemoryAllocator,
};

/// Build `DeviceFeatures` enabling base required features plus optional compute features
/// (int64/int16/int8, 8/16-bit storage, etc.) whenever supported by `physical_device`.
pub fn select_device_features(
    physical_device: &PhysicalDevice,
    required: DeviceFeatures,
) -> DeviceFeatures {
    let sup = physical_device.supported_features();
    let mut f = required;

    if sup.shader_int64 {
        f.shader_int64 = true;
    }
    if sup.shader_float64 {
        f.shader_float64 = true;
    }
    if sup.shader_int16 {
        f.shader_int16 = true;
    }
    if sup.shader_int8 {
        f.shader_int8 = true;
    }
    if sup.storage_buffer16_bit_access {
        f.storage_buffer16_bit_access = true;
    }
    if sup.storage_buffer8_bit_access {
        f.storage_buffer8_bit_access = true;
    }
    if sup.uniform_and_storage_buffer8_bit_access {
        f.uniform_and_storage_buffer8_bit_access = true;
    }
    if sup.vulkan_memory_model {
        f.vulkan_memory_model = true;
    }
    if sup.vulkan_memory_model_device_scope {
        f.vulkan_memory_model_device_scope = true;
    }
    if sup.multi_draw_indirect {
        f.multi_draw_indirect = true;
    }
    if sup.draw_indirect_count {
        f.draw_indirect_count = true;
    }
    if sup.shader_clip_distance {
        f.shader_clip_distance = true;
    }

    f
}

/// Headless Vulkan context for CLI benchmarking without creating a window.
pub struct HeadlessVulkan {
    pub device: Arc<Device>,
    pub queue: Arc<Queue>,
    pub memory_allocator: Arc<StandardMemoryAllocator>,
    pub gpu_name: String,
    pub gpu_type: String,
    pub subgroup_size: u32,
}

impl HeadlessVulkan {
    pub fn new() -> Self {
        let library = VulkanLibrary::new().expect("Failed to load Vulkan library");
        let instance = Instance::new(
            library,
            InstanceCreateInfo {
                flags: InstanceCreateFlags::ENUMERATE_PORTABILITY,
                ..Default::default()
            },
        )
        .expect("Failed to create Vulkan instance");

        let (physical_device, queue_family_index) = instance
            .enumerate_physical_devices()
            .expect("Failed to enumerate Vulkan devices")
            .filter_map(|p| {
                p.queue_family_properties()
                    .iter()
                    .enumerate()
                    .position(|(_, q)| q.queue_flags.intersects(QueueFlags::COMPUTE))
                    .map(|i| (p, i as u32))
            })
            .min_by_key(|(p, _)| match p.properties().device_type {
                PhysicalDeviceType::DiscreteGpu => 0,
                PhysicalDeviceType::IntegratedGpu => 1,
                PhysicalDeviceType::VirtualGpu => 2,
                _ => 3,
            })
            .expect("No suitable compute-capable Vulkan GPU found");

        let props = physical_device.properties();
        let gpu_name = props.device_name.clone();
        let gpu_type = format!("{:?}", props.device_type);
        let subgroup_size = props.subgroup_size.unwrap_or(32);

        let enabled_features = select_device_features(&physical_device, DeviceFeatures::empty());

        let (device, mut queues) = Device::new(
            physical_device,
            DeviceCreateInfo {
                enabled_extensions: DeviceExtensions::empty(),
                enabled_features,
                queue_create_infos: vec![QueueCreateInfo {
                    queue_family_index,
                    ..Default::default()
                }],
                ..Default::default()
            },
        )
        .expect("Failed to create headless Vulkan device");

        let queue = queues.next().unwrap();
        let memory_allocator = Arc::new(StandardMemoryAllocator::new_default(device.clone()));

        Self {
            device,
            queue,
            memory_allocator,
            gpu_name,
            gpu_type,
            subgroup_size,
        }
    }
}
