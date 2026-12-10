#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "AMSError.hpp"
#include "AMSTensor.hpp"
#include "ArrayRef.hpp"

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
