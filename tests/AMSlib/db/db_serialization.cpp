#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "wf/serialization.hpp"

using namespace ams;
using namespace ams::db;

namespace
{
constexpr uint64_t rank = (uint64_t{1} << 40) + 7;
const std::string domain = u8"physics-μ";

template <typename Input, typename Output>
void fixture(const std::string& name)
{
  const char* directory = std::getenv("AMS_SERIALIZATION_FIXTURES");
  REQUIRE(directory != nullptr);
  const std::string prefix = std::string(directory) + "/" + name;
  std::vector<Input> first{Input{1}, Input{-2}, Input{3.5}, Input{0.125}};
  std::vector<Input> second{static_cast<Input>(1.0000000000000002),
                            static_cast<Input>(9007199254740991.0)};
  std::vector<Output> result{static_cast<Output>(1.0000000000000002),
                             static_cast<Output>(-2.0000000000000004),
                             static_cast<Output>(9007199254740991.0),
                             static_cast<Output>(1e-100)};
  std::vector<AMSTensor> inputs;
  inputs.push_back(AMSTensor::view(first.data(), {2, 2}, {2, 1}, AMS_HOST));
  inputs.push_back(AMSTensor::view(second.data(), {2, 1}, {1, 1}, AMS_HOST));
  std::vector<AMSTensor> outputs;
  outputs.push_back(AMSTensor::view(result.data(), {2, 2}, {2, 1}, AMS_HOST));
  AMSMessage message(9, rank, domain, inputs, outputs);
  REQUIRE(message.rank() == rank);
  auto decoded = AMSMsgHeader::decode(message.data(), message.size());
  REQUIRE(decoded.has_value());
  CHECK(decoded->version == 2);
  CHECK(decoded->hsize == 28);
  CHECK(decoded->reserved == 0);
  CHECK(decoded->mpi_rank == rank);
  CHECK(decoded->frame_size == message.size());
  CHECK(decoded->domain_size == domain.size());
  CHECK(decoded->in_dim == 2);
  CHECK(decoded->out_dim == 1);

  std::ifstream pythonFile(prefix + ".python", std::ios::binary);
  REQUIRE(pythonFile.good());
  const std::vector<uint8_t> pythonBytes{std::istreambuf_iterator<char>(
                                             pythonFile),
                                         {}};
  auto pythonHeader =
      AMSMsgHeader::decode(pythonBytes.data(), pythonBytes.size());
  REQUIRE(pythonHeader.has_value());
  CHECK(pythonHeader->mpi_rank == rank);
  CHECK(pythonHeader->frame_size == message.size());
  std::vector<uint8_t> reencoded(AMSMsgHeader::size());
  REQUIRE(pythonHeader->encode(reencoded.data(), reencoded.size()).has_value());
  CHECK(std::equal(reencoded.begin(), reencoded.end(), pythonBytes.begin()));
  CHECK(std::vector<uint8_t>(message.data(), message.data() + message.size()) ==
        pythonBytes);
  std::ofstream cppFile(prefix + ".cpp", std::ios::binary);
  cppFile.write(reinterpret_cast<const char*>(message.data()), message.size());
  REQUIRE(cppFile.good());
}
}  // namespace

TEST_CASE("AMS serialization C++ and Python fixtures agree", "[interop]")
{
  fixture<float, float>("float32");
  fixture<double, double>("float64");
  fixture<float, double>("mixed_sides");

  auto empty = AMSTensor::view<float>(nullptr, {0, 2}, {2, 1}, AMS_HOST);
  AMSMessage message(0, rank, domain, empty, empty);
  CHECK(AMSMsgHeader::decode(message.data(), message.size()).has_value());
}

TEST_CASE(
    "AMS serialization transfers frame ownership through moves and sharing",
    "[ownership]")
{
  static_assert(!std::is_copy_constructible_v<AMSMessage>);
  static_assert(!std::is_copy_assignable_v<AMSMessage>);
  static_assert(std::is_nothrow_move_constructible_v<AMSMessage>);
  static_assert(std::is_nothrow_move_assignable_v<AMSMessage>);

  float value = 1;
  auto tensor = AMSTensor::view(&value, {1, 1}, {1, 1}, AMS_HOST);
  std::shared_ptr<uint8_t> shared;
  size_t frameSize = 0;
  {
    AMSMessage first(uint64_t{1} << 40, rank, domain, tensor, tensor);
    auto* frame = first.data();
    frameSize = first.size();
    REQUIRE(frame != nullptr);

    AMSMessage second(std::move(first));
    CHECK(first.data() == nullptr);
    CHECK(second.data() == frame);
    CHECK(second.id() == (uint64_t{1} << 40));

    AMSMessage third(2, rank, domain, tensor, tensor);
    CHECK(third.data() != frame);
    third = std::move(second);
    CHECK(second.data() == nullptr);
    CHECK(third.data() == frame);

    shared = third.release_shared();
    CHECK(third.data() == nullptr);
    CHECK(shared.get() == frame);
    CHECK_FALSE(third.release_shared());
  }
  REQUIRE(shared);
  const auto header = AMSMsgHeader::decode(shared.get(), frameSize);
  REQUIRE(header.has_value());
  CHECK(header->mpi_rank == rank);

  {
    AMSMessage temporary(3, rank, domain, tensor, tensor);
    REQUIRE(temporary.data() != nullptr);
  }
}

TEST_CASE("AMS serialization rejects unsupported or mixed bundle dtypes",
          "[dtype]")
{
  float f = 1;
  double d = 1;
  int32_t i = 1;
  int64_t l = 1;
  auto single = AMSTensor::view(&f, {1, 1}, {1, 1}, AMS_HOST);
  auto dbl = AMSTensor::view(&d, {1, 1}, {1, 1}, AMS_HOST);
  auto integer = AMSTensor::view(&i, {1, 1}, {1, 1}, AMS_HOST);
  auto longInteger = AMSTensor::view(&l, {1, 1}, {1, 1}, AMS_HOST);
  std::vector<AMSTensor> mixed;
  mixed.push_back(AMSTensor::view(single));
  mixed.push_back(AMSTensor::view(dbl));
  CHECK_THROWS_AS(AMSMessage(0, rank, domain, integer, single),
                  std::invalid_argument);
  CHECK_THROWS_AS(AMSMessage(0, rank, domain, single, longInteger),
                  std::invalid_argument);
  CHECK_THROWS_AS(AMSMessage(0, rank, domain, mixed, single),
                  std::invalid_argument);
  CHECK_THROWS_AS(AMSMessage(0, rank, domain, single, mixed),
                  std::invalid_argument);
}

TEST_CASE("AMS serialization rejects invalid headers and producer descriptors",
          "[parser]")
{
  float value = 1;
  auto tensor = AMSTensor::view(&value, {1, 1}, {1, 1}, AMS_HOST);
  AMSMessage message(0, rank, domain, tensor, tensor);
  CHECK_FALSE(AMSMsgHeader::decode(nullptr, message.size()));
  for (size_t length = 0; length < message.size(); ++length)
    CHECK_FALSE(AMSMsgHeader::decode(message.data(), length));
  for (uint8_t version : {0, 1, 3, 12, 16}) {
    message.data()[0] = version;
    CHECK_FALSE(AMSMsgHeader::decode(message.data(), message.size()));
  }
  message.data()[0] = 2;
  message.data()[2] = 1;
  CHECK_FALSE(AMSMsgHeader::decode(message.data(), message.size()));

  CHECK_THROWS_AS(AMSMessage(0, rank, domain, {}, tensor),
                  std::invalid_argument);
  CHECK_THROWS_AS(AMSMessage(0, rank, domain, tensor, {}),
                  std::invalid_argument);
  auto scalar = AMSTensor::view(&value, {}, {}, AMS_HOST);
  auto device = AMSTensor::view(&value, {1, 1}, {1, 1}, AMS_DEVICE);
  CHECK_THROWS_AS(AMSMessage(0, rank, domain, scalar, tensor),
                  std::invalid_argument);
  CHECK_THROWS_AS(AMSMessage(0, rank, domain, device, tensor),
                  std::invalid_argument);
  std::vector<float> data(8);
  auto strided = AMSTensor::view(data.data(), {2, 2}, {4, 1}, AMS_HOST);
  CHECK_THROWS_AS(AMSMessage(0, rank, domain, strided, tensor),
                  std::invalid_argument);
}

TEST_CASE("AMS serialization copies domain bytes unchanged", "[parser]")
{
  float value = 1;
  auto tensor = AMSTensor::view(&value, {1, 1}, {1, 1}, AMS_HOST);
  for (const auto& bytes :
       {std::string{}, domain, std::string("raw\0\xff", 5)}) {
    AMSMessage message(0, rank, bytes, tensor, tensor);
    const auto header = AMSMsgHeader::decode(message.data(), message.size());
    REQUIRE(header.has_value());
    CHECK(header->domain_size == bytes.size());
    CHECK(std::string(reinterpret_cast<const char*>(message.data() +
                                                    AMSMsgHeader::size()),
                      bytes.size()) == bytes);
  }
}

TEST_CASE("AMS serialization checks the host byte order", "[parser]")
{
  const uint32_t probe = 0x01020304;
  std::array<uint8_t, sizeof(probe)> bytes{};
  std::memcpy(bytes.data(), &probe, sizeof(probe));
  const bool littleEndian = bytes == std::array<uint8_t, 4>{4, 3, 2, 1};
  INFO("Detected little-endian host: " << littleEndian);

  AMSMsgHeader header;
  header.frame_size = 102;
  header.in_dim = 1;
  header.out_dim = 1;
  std::vector<uint8_t> buffer(header.frame_size, 0xa5);
  const auto original = buffer;
  const auto encoded = header.encode(buffer.data(), buffer.size());
  const auto decoded = AMSMsgHeader::decode(buffer.data(), buffer.size());
  float value = 1;
  auto tensor = AMSTensor::view(&value, {1, 1}, {1, 1}, AMS_HOST);
  auto construct = [&] { AMSMessage message(0, rank, domain, tensor, tensor); };
  if (littleEndian) {
    REQUIRE(encoded.has_value());
    CHECK(*encoded == AMSMsgHeader::size());
    REQUIRE(decoded.has_value());
    CHECK(decoded->frame_size == header.frame_size);
    CHECK_NOTHROW(construct());
  } else {
    const std::string diagnostic =
        "AMS serialization requires a little-endian system.";
    REQUIRE_FALSE(encoded.has_value());
    CHECK(encoded.error().getMessage() == diagnostic);
    CHECK(buffer == original);
    REQUIRE_FALSE(decoded.has_value());
    CHECK(decoded.error().getMessage() == diagnostic);
    CHECK_THROWS_AS(construct(), std::runtime_error);
    CHECK_THROWS_WITH(construct(), diagnostic);
  }
}
