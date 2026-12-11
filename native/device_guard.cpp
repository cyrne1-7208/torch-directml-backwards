#include "module.h"

#include <c10/core/impl/DeviceGuardImplInterface.h>

namespace
{
    using c10::impl::DeviceGuardImplInterface;
    using c10::impl::DeviceGuardImplRegistrar;
    using torch_dml::InvokeMethod;

    class DmlGuardImpl final : public DeviceGuardImplInterface
    {
    public:
        explicit DmlGuardImpl(const void* legacy) : m_legacy(legacy)
        {
        }

        c10::DeviceType type() const override
        {
            return c10::DeviceType::PrivateUse1;
        }
        c10::Device exchangeDevice(c10::Device device) const override
        {
            return InvokeMethod<0x69c0, c10::Device, c10::Device>(m_legacy, device);
        }
        c10::Device getDevice() const override
        {
            return InvokeMethod<0x69c0, c10::Device>(m_legacy);
        }
        // These upstream methods are no-ops; do not add independent device state.
        void setDevice(c10::Device) const override
        {
        }
        void uncheckedSetDevice(c10::Device) const noexcept override
        {
        }
        c10::Stream getStream(c10::Device device) const override
        {
            return InvokeMethod<0x69f0, c10::Stream, c10::Device>(m_legacy, device);
        }
        c10::Stream getDefaultStream(c10::Device device) const override
        {
            return InvokeMethod<0x69f0, c10::Stream, c10::Device>(m_legacy, device);
        }
        c10::Stream exchangeStream(c10::Stream stream) const override
        {
            return InvokeMethod<0x6a40, c10::Stream, c10::Stream>(m_legacy, stream);
        }
        bool queryStream(const c10::Stream& stream) const override
        {
            TORCH_CHECK(stream.id() == 0, "DirectML only supports the default stream");
            TORCH_CHECK(stream.device_type() == type(), "Expected a DirectML stream");
            const auto index = stream.device_index();
            TORCH_CHECK(index >= 0 && index < deviceCount(), "Invalid DirectML device index: ", index);
            return torch_dml::QueryDevice(index);
        }
        void synchronizeStream(const c10::Stream& stream) const override
        {
            TORCH_CHECK(stream.id() == 0, "DirectML only supports the default stream");
            TORCH_CHECK(stream.device_type() == type(), "Expected a DirectML stream");
            synchronizeDevice(stream.device_index());
        }
        void synchronizeDevice(c10::DeviceIndex index) const override
        {
            TORCH_CHECK(index >= 0 && index < deviceCount(), "Invalid DirectML device index: ", index);
            torch_dml::SynchronizeDevice(index);
        }
        void destroyEvent(void*, c10::DeviceIndex) const noexcept override
        {
        }
        void record(void** event,
                    const c10::Stream& stream,
                    c10::DeviceIndex device,
                    c10::EventFlag flag) const override
        {
            InvokeMethod<0x6b40, void, void**, const c10::Stream&, c10::DeviceIndex, c10::EventFlag>(
                m_legacy, event, stream, device, flag);
        }
        void block(void* event, const c10::Stream& stream) const override
        {
            InvokeMethod<0x6b80, void, void*, const c10::Stream&>(m_legacy, event, stream);
        }
        bool queryEvent(void* event) const override
        {
            return InvokeMethod<0x6bc0, bool, void*>(m_legacy, event);
        }
        c10::DeviceIndex deviceCount() const noexcept override
        {
            return InvokeMethod<0x6a90, c10::DeviceIndex>(m_legacy);
        }

    private:
        const void* m_legacy;
    };
} // namespace

extern "C" __declspec(dllexport) DeviceGuardImplRegistrar* tdml_guard_register(DeviceGuardImplRegistrar* self,
                                                                              c10::DeviceType device,
                                                                              const DeviceGuardImplInterface* legacy)
{
    // The original DLL owns the legacy object; replace only the interface registered with PyTorch.
    // The registry does not take ownership, so retain the guard through shutdown as upstream does.
    const auto* guard = new DmlGuardImpl(legacy);
    auto* registrar = new (self) DeviceGuardImplRegistrar(device, guard);
    // Register the original backend name so current autograd can discover the accelerator.
    c10::register_privateuse1_backend("privateuseone");
    torch_dml::RegisterAmp();
    return registrar;
}
