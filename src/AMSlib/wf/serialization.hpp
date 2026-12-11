#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "AMSError.hpp"
#include "AMSTensor.hpp"
#include "ArrayRef.hpp"

/**
 * @brief All values are little-endian. The frame structure is:
 *
 * HEADER (28 bytes):
 *   - 1 byte:  version          (always 2 for v2 format)
 *   - 1 byte:  header size      (always 28)
 *   - 2 bytes: reserved         (always 0)
 *   - 8 bytes: MPI rank         (uint64_t, 0 if not using MPI). Limit max: 2^64-1
 *   - 8 bytes: frame size       (uint64_t, total bytes in frame). Limit max: 2^64-1
 *   - 4 bytes: domain size      (uint32_t, length of domain string). Limit max: 2^32-1
 *   - 2 bytes: input tensors    (uint16_t, number of input tensors). Limit max: 65535
 *   - 2 bytes: output tensors   (uint16_t, number of output tensors). Limit max: 65535
 *
 * |_Ver_|_HSize_|_Rsvd__|___Rank___(8B)___|__FrameSize_(8B)__|_DomSize_(4B)_|_In_|_Out_|
 * ^     ^       ^       ^                  ^                  ^              ^    ^     ^
 * | B0  |  B1   | B2-B3 |     B4-B11       |     B12-B19      |   B20-B23    |B24 | B26 |
 *                                                                             -B25 -B27
 *
 * TENSOR FORMAT (per tensor):
 *   - 1 byte:       dtype code      (1=float32, 2=float64)
 *   - 8 bytes:      dimension count (uint64_t, number of dimensions)
 *   - 8 bytes:      payload bytes   (uint64_t, total bytes of tensor data)
 *   - dim * 8 bytes: shape          (uint64_t per dimension, e.g., [rows, cols])
 *   - dim * 8 bytes: strides        (uint64_t per dimension, C-order/contiguous)
 *   - nbytes:       tensor data     (IEEE-754 float32 or float64 values)
 *
 * |_DType_|__Dim_(8B)__|__Bytes_(8B)_|__Shape[0..dim-1]__|__Strides[0..dim-1]__|__Data__|
 * ^       ^            ^              ^                   ^                      ^        ^
 * |  B0   |   B1-B8    |   B9-B16     | B17-(17+dim*8-1)  | (17+dim*8)-(17+dim*16-1) | ...
 *
 * SIZE LIMITS:
 *   - Maximum tensors per side: 65,535 (uint16_t)
 *   - Maximum domain string: 4,294,967,295 bytes (uint32_t)
 *   - Maximum frame size: 2^64-1 bytes (uint64_t), but practical limit is 512 MB for RabbitMQ compatibility
 *   - Supported dtypes: float32 (4 bytes) and float64 (8 bytes) only
 *   - Tensors must be contiguous, C-order, and host-resident
 *
 */

namespace ams::db
{
// Requires a little-endian host, fields are copied individually
struct AMSMsgHeader {
  uint8_t version = 2;
  uint8_t hsize = 28;
  uint16_t reserved = 0;
  uint64_t mpi_rank = 0;
  uint64_t frame_size = 0;
  uint32_t domain_size = 0;
  uint16_t in_dim = 0;
  uint16_t out_dim = 0;

  static constexpr size_t size() { return 28; }
  AMSExpected<size_t> encode(uint8_t* data, size_t length) const;
  // length is the available frame buffer, including any concatenated frames.
  static AMSExpected<AMSMsgHeader> decode(const uint8_t* data, size_t length);
};

/// \brief Builds a serialized frame for caller-managed ownership.
///
/// Construction validates before allocating through ResourceManager on AMS_HOST
/// and guards the buffer with RAII until construction succeeds. Afterward, adopt
/// data() immediately into a smart pointer using AMSMessageDeleter. AMSMessage's
/// destructor does not free the buffer, and copying or moving the message only
/// copies its raw pointer and metadata; it does not transfer buffer ownership.
///
/// The publisher uses shared ownership so queued messages can outlive this object:
/// \code
/// AMSMessage message(id, rank, domain, inputs, outputs);
/// std::shared_ptr<uint8_t> buffer(message.data(), AMSMessage::getDeleter());
/// \endcode
/// Include <memory> for smart pointers. Adopt each allocation only once; share
/// the resulting smart pointer instead of wrapping data() again.
class AMSMessage
{
public:
  AMSMessage() = default;
  AMSMessage(int id,
             uint64_t rank,
             const std::string& domain,
             ArrayRef<AMSTensor> inputs,
             ArrayRef<AMSTensor> outputs);

  /// \brief Stateless cleanup callable for buffers allocated by AMSMessage.
  ///
  /// Calls ResourceManager::deallocate<uint8_t>(data, AMS_HOST), matching the
  /// allocation path. Use with unique_ptr or shared_ptr instead of their default
  /// delete operation. It stores no message or allocator reference, so it may
  /// outlive the AMSMessage, but the host allocator must remain valid and unchanged
  /// until all message buffers have been released.
  struct AMSMessageDeleter {
    void operator()(void* data) const;
  };

  /// \brief Returns a cleanup callable; does not free or detach the buffer.
  ///
  /// Pass this value alongside data() when constructing an owning smart pointer.
  /// The smart pointer invokes it when its ownership ends.
  static AMSMessageDeleter getDeleter() { return {}; }

  /// \brief Returns the frame pointer without changing ownership or clearing it.
  /// Valid for size() bytes while the caller's owning smart pointer retains it.
  uint8_t* data() const { return _data; }
  int id() const { return _id; }
  uint64_t rank() const { return _rank; }
  size_t size() const { return _total_size; }

private:
  int _id = 0;
  uint64_t _rank = 0;
  uint8_t* _data = nullptr;
  size_t _total_size = 0;
};
}  // namespace ams::db
