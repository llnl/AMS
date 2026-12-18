#include "wf/serialization.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "wf/resource_manager.hpp"

namespace ams::db
{
namespace
{
AMSStatus validateHostByteOrder()
{
  static const bool littleEndian = [] {
    const uint16_t probe = 1;
    uint8_t firstByte = 0;
    std::memcpy(&firstByte, &probe, sizeof(firstByte));
    return firstByte == 1;
  }();
  if (!littleEndian)
    return AMS_MAKE_ERROR(AMSErrorType::Generic,
                          "AMS serialization requires a little-endian system.");
  return {};
}

template <typename T>
void writeLE(uint8_t*& dest, T value)
{
  static_assert(std::is_unsigned_v<T>);
  std::memcpy(dest, &value, sizeof(value));
  dest += sizeof(value);
}

template <typename T>
T readLE(const uint8_t*& source)
{
  static_assert(std::is_unsigned_v<T>);
  T value = 0;
  std::memcpy(&value, source, sizeof(value));
  source += sizeof(value);
  return value;
}

// Canonical C-order element strides also give empty tensors a stable encoding.
std::vector<uint64_t> canonicalStrides(const AMSTensor& tensor)
{
  std::vector<uint64_t> strides(tensor.dim());
  size_t stride = 1;
  for (size_t i = tensor.dim(); i-- > 0;) {
    strides[i] = stride;
    stride *= static_cast<size_t>(tensor.sizes()[i]);
  }
  return strides;
}

AMSExpected<size_t> validateBundle(ArrayRef<AMSTensor> tensors)
{
  if (tensors.empty() || tensors.size() > std::numeric_limits<uint16_t>::max())
    return AMS_MAKE_ERROR(AMSErrorType::Generic,
                          "RMQ requires 1..65535 tensors per side");
  size_t size = 0;
  for (const auto& tensor : tensors) {
    if (!tensor.valid())
      return AMS_MAKE_ERROR(AMSErrorType::Generic, "RMQ tensor is invalid");
    if (tensor.dtype() != AMS_SINGLE && tensor.dtype() != AMS_DOUBLE)
      return AMS_MAKE_ERROR(AMSErrorType::Generic,
                            "RMQ supports only float32 and float64 tensors");
    if (tensor.dtype() != tensors[0].dtype())
      return AMS_MAKE_ERROR(AMSErrorType::Generic,
                            "RMQ requires homogeneous dtype within each side");
    if (tensor.location() != AMS_HOST || !tensor.contiguous())
      return AMS_MAKE_ERROR(AMSErrorType::Generic,
                            "RMQ requires contiguous host tensors");
    if (tensor.dim() == 0)
      return AMS_MAKE_ERROR(AMSErrorType::Generic,
                            "RMQ scalar tensors are unsupported");
    if (tensor.dim() != tensors[0].dim() ||
        !std::equal(tensor.sizes().begin(),
                    tensor.sizes().end() - 1,
                    tensors[0].sizes().begin()))
      return AMS_MAKE_ERROR(AMSErrorType::InvalidShapes,
                            "RMQ tensor shapes cannot concatenate on the last "
                            "axis");
    size_t elements = 1;
    for (const auto extent : tensor.sizes()) {
      if (extent < 0)
        return AMS_MAKE_ERROR(AMSErrorType::InvalidShapes,
                              "RMQ negative tensor dimension");
      elements *= static_cast<size_t>(extent);
    }
    const size_t element_size = (tensor.dtype() == AMS_SINGLE ? 4 : 8);
    // Check for multiplication overflow before computing
    if (elements &&
        element_size > std::numeric_limits<size_t>::max() / elements) {
      return AMS_MAKE_ERROR(AMSErrorType::Generic,
                            "RMQ tensor size exceeds SIZE_MAX");
    }
    const auto bytes = elements * element_size;
    if (bytes != tensor.nbytes() || (bytes && tensor.data_ptr() == nullptr))
      return AMS_MAKE_ERROR(AMSErrorType::Generic,
                            "RMQ tensor payload length is inconsistent");
    const size_t tensor_overhead = 17 + static_cast<size_t>(tensor.dim()) * 16;
    const size_t to_add =
        tensor_overhead + bytes;  // bytes already validated above
    // Check for addition overflow before accumulating
    if (to_add > std::numeric_limits<size_t>::max() - size) {
      return AMS_MAKE_ERROR(AMSErrorType::Generic,
                            "RMQ bundle size exceeds SIZE_MAX");
    }
    size += to_add;
  }
  return size;
}

void writeTensor(uint8_t*& dest, const AMSTensor& tensor)
{
  writeLE(dest, static_cast<uint8_t>(tensor.dtype() == AMS_SINGLE ? 1 : 2));
  writeLE(dest, static_cast<uint64_t>(tensor.dim()));
  writeLE(dest, static_cast<uint64_t>(tensor.nbytes()));
  for (auto extent : tensor.sizes())
    writeLE(dest, static_cast<uint64_t>(extent));
  for (auto stride : canonicalStrides(tensor))
    writeLE(dest, stride);

  static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
  static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
  if (tensor.nbytes()) std::memcpy(dest, tensor.data_ptr(), tensor.nbytes());
  dest += tensor.nbytes();
}

/// Validates header field consistency but does NOT check whether the frame fits
/// in the available buffer. That check is performed separately in decode().
AMSStatus validateHeaderFields(const AMSMsgHeader& header)
{
  if (header.version != 2)
    return AMS_MAKE_ERROR(AMSErrorType::Generic,
                          "Unsupported RMQ version; expected v2");
  if (header.hsize != AMSMsgHeader::size() || header.reserved != 0)
    return AMS_MAKE_ERROR(AMSErrorType::Generic,
                          "Invalid RMQ header size or reserved field");
  if (header.in_dim == 0 || header.out_dim == 0)
    return AMS_MAKE_ERROR(AMSErrorType::Generic,
                          "RMQ tensor lists must not be empty");
  const uint64_t minimum =
      AMSMsgHeader::size() + static_cast<uint64_t>(header.domain_size) +
      (static_cast<uint64_t>(header.in_dim) + header.out_dim) * 33;
  if (header.frame_size < minimum)
    return AMS_MAKE_ERROR(AMSErrorType::Generic, "Inconsistent RMQ frame size");
  return {};
}
}  // namespace

AMSExpected<size_t> AMSMsgHeader::encode(uint8_t* data, size_t length) const
{
  const auto hostStatus = validateHostByteOrder();
  if (!hostStatus) return MakeError<size_t>(hostStatus.error());
  if (!data || length < size())
    return AMS_MAKE_ERROR(AMSErrorType::Generic, "Truncated RMQ header buffer");
  auto status = validateHeaderFields(*this);
  if (!status) return MakeError<size_t>(status.error());
  writeLE(data, version);
  writeLE(data, hsize);
  writeLE(data, reserved);
  writeLE(data, mpi_rank);
  writeLE(data, frame_size);
  writeLE(data, domain_size);
  writeLE(data, in_dim);
  writeLE(data, out_dim);
  return size();
}

AMSExpected<AMSMsgHeader> AMSMsgHeader::decode(const uint8_t* data,
                                               size_t length)
{
  const auto hostStatus = validateHostByteOrder();
  if (!hostStatus) return MakeError<AMSMsgHeader>(hostStatus.error());
  if (!data || length < size())
    return AMS_MAKE_ERROR(AMSErrorType::Generic, "Truncated RMQ header");
  AMSMsgHeader header;
  header.version = readLE<uint8_t>(data);
  header.hsize = readLE<uint8_t>(data);
  header.reserved = readLE<uint16_t>(data);
  header.mpi_rank = readLE<uint64_t>(data);
  header.frame_size = readLE<uint64_t>(data);
  header.domain_size = readLE<uint32_t>(data);
  header.in_dim = readLE<uint16_t>(data);
  header.out_dim = readLE<uint16_t>(data);
  auto status = validateHeaderFields(header);
  if (!status) return MakeError<AMSMsgHeader>(status.error());
  if (header.frame_size > length)
    return AMS_MAKE_ERROR(AMSErrorType::Generic, "Truncated RMQ frame payload");
  return header;
}

AMSMessage::AMSMessage(uint64_t id,
                       uint64_t rank,
                       const std::string& domain,
                       ArrayRef<AMSTensor> inputs,
                       ArrayRef<AMSTensor> outputs)
    : _id(id), _rank(rank)
{
  const auto hostStatus = validateHostByteOrder();
  if (!hostStatus) throw std::runtime_error(hostStatus.error().getMessage());
  if (domain.size() > std::numeric_limits<uint32_t>::max())
    throw std::invalid_argument("RMQ domain must fit uint32 length");
  const auto inputSize = validateBundle(inputs);
  if (!inputSize) throw std::invalid_argument(inputSize.error().getMessage());
  const auto outputSize = validateBundle(outputs);
  if (!outputSize) throw std::invalid_argument(outputSize.error().getMessage());
  // Validate sum won't overflow (checkedAdd pattern repeated)
  size_t total = AMSMsgHeader::size();  // 28, can't overflow
  if (domain.size() > std::numeric_limits<size_t>::max() - total) {
    throw std::invalid_argument("RMQ message size exceeds SIZE_MAX");
  }
  total += domain.size();
  if (*inputSize > std::numeric_limits<size_t>::max() - total) {
    throw std::invalid_argument("RMQ message size exceeds SIZE_MAX");
  }
  total += *inputSize;
  if (*outputSize > std::numeric_limits<size_t>::max() - total) {
    throw std::invalid_argument("RMQ message size exceeds SIZE_MAX");
  }
  _total_size = total + *outputSize;
  AMSMsgHeader header;
  header.mpi_rank = rank;
  header.frame_size = _total_size;
  header.domain_size = static_cast<uint32_t>(domain.size());
  header.in_dim = static_cast<uint16_t>(inputs.size());
  header.out_dim = static_cast<uint16_t>(outputs.size());

  auto& rm = ResourceManager::getInstance();
  std::unique_ptr<uint8_t, AMSMessageDeleter> buffer(
      rm.allocate<uint8_t>(_total_size, AMS_HOST));
  if (!buffer) throw std::bad_alloc();
  auto written = header.encode(buffer.get(), _total_size);
  if (!written) throw std::invalid_argument(written.error().getMessage());
  auto* dest = buffer.get() + *written;
  // Guard memcpy to avoid UB with potentially-null domain.data() when empty
  if (!domain.empty()) {
    std::memcpy(dest, domain.data(), domain.size());
  }
  dest += domain.size();
  for (const auto& tensor : inputs)
    writeTensor(dest, tensor);
  for (const auto& tensor : outputs)
    writeTensor(dest, tensor);
  _data = std::move(buffer);
}

std::shared_ptr<uint8_t> AMSMessage::release_shared()
{
  return std::shared_ptr<uint8_t>(std::move(_data));
}

void AMSMessage::AMSMessageDeleter::operator()(uint8_t* data) const
{
  ResourceManager::getInstance().deallocate(data, AMS_HOST);
}
}  // namespace ams::db
