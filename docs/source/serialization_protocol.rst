AMS Serialization Protocol
==========================

Wire layout
-----------

All metadata and IEEE-754 floating-point payloads use little-endian byte order.
Fields are serialized individually without native structure padding or alignment.
The fixed header is 28 bytes (Python ``<BBHQQIHH``); there is no magic field.

.. list-table:: Header
   :header-rows: 1

   * - Offset
     - Field
     - Type / value
   * - 0
     - Version
     - uint8, 2
   * - 1
     - Header size
     - uint8, 28
   * - 2
     - Reserved
     - uint16, 0
   * - 4
     - MPI rank
     - uint64
   * - 12
     - Complete frame size, including header
     - uint64
   * - 20
     - Domain-name byte length
     - uint32
   * - 24
     - Input tensor count
     - uint16
   * - 26
     - Output tensor count
     - uint16

The UTF-8 domain name immediately follows the header, without a terminator.
Input tensors follow in bundle order, then output tensors. Each tensor contains:

1. A uint8 dtype code: **1 = float32**, **2 = float64**.
2. A uint64 dimension count.
3. A uint64 payload byte length.
4. One uint64 extent per dimension.
5. One uint64 element stride per dimension (not byte strides).
6. The contiguous C-order payload.

The payload length must equal the product of the extents times the dtype size.
Writers emit canonical C-order strides; readers also accept arbitrary strides
on singleton axes and empty tensors, which do not change the contiguous payload.
Sizes and descriptor arrays are checked against the available frame before
reading payloads. Python decoding rejects trailing bytes inside a frame,
truncated frames, invalid UTF-8, unsupported versions or dtypes, and inconsistent
lengths or strides.

Both sides require at least one tensor. Scalar tensors are rejected; zero-row
tensors are valid. Each side must have a homogeneous dtype, but inputs and
outputs can have different dtypes. Integer and other unsupported tensors are
rejected without casting. C++ serialization requires contiguous host tensors
and validates these conditions in release builds too. Shapes within each side
must agree except on the last axis, where the Python API combines tensors.

Shared codecs
-------------

``src/AMSlib/wf/serialization.hpp`` and ``serialization.cpp`` implement the C++
codec independently of the broker, including when ``ENABLE_RMQ=Off``.
``AMSMsgHeader::decode(data, length)`` returns ``AMSExpected<AMSMsgHeader>`` and
checks the header against the available frame buffer. MPI rank accessors
preserve all 64 bits. Bundle validation returns ``AMSExpected<size_t>`` with
the serialized byte count or an ``AMSError``; construction checks both bundles
before allocating and raises ``std::invalid_argument`` with the validation
diagnostic on failure. Construction protects the message allocation with RAII
until the existing publisher buffer handoff.

The C++ codec requires a little-endian host and IEEE-754 float32/float64.
A cached C++17 byte probe checks host order before message allocation and
before header encoding or decoding touches wire fields. Unsupported hosts
receive ``AMS serialization requires a little-endian system.``: header
operations return an ``AMSExpected`` error, and message construction throws
``std::runtime_error``. Fixed-width fields are copied individually with
``memcpy``; nonempty payloads are copied unchanged without byte reversal.

C++ callers must supply UTF-8 domain names and serialized sizes that fit
``size_t``. The codec copies domain bytes unchanged and retains the uint32
domain byte-length limit; it does not validate UTF-8 or check size arithmetic
for overflow. ``AMSTensor`` validation is unchanged. Canonical C-order strides
are computed when writing descriptors.

Python uses ``ams.serialization`` (NumPy required, no broker dependency)::

    from ams.serialization import AMSMessage, encode_message

    body = encode_message("physics", [inputs], [outputs], mpi_rank=2**40)
    domain, inputs_array, outputs_array = AMSMessage(body).decode()

``AMSMessage`` remains available from ``ams.rmq``. The debugging
``AMSMessage.encode`` method, ``tools/rmq/send_ams.py``,
``tools/rmq/recv_binary.py``, and ``scripts/rmq_consumer.py`` use this same codec.
Install the AMS Python package with ``python -m pip install -e .`` from the
repository root before using these tools; the broker tools also require pika.
On LC, first prepare the Spack-aware Python environment described in the
installation documentation.

Python continues validating UTF-8 during decoding and converting explicitly
big-endian NumPy arrays to the little-endian wire format.

The decoding API returns ``(domain, inputs_array, outputs_array)``. Tensors
within each side concatenate along the last axis. Multiple frames in one body
concatenate along the first axis only if their domains, MPI ranks, per-side
tensor counts, per-tensor dtypes, and per-tensor shapes after the first dimension
match. Row counts may vary. Incompatible frames raise an error rather than
silently merging data or changing precision.

C++ message buffer ownership
----------------------------

``AMSMessage`` allocates its serialized frame through ``ResourceManager`` using
``AMS_HOST`` memory. ``AMSMessageDeleter`` is the stateless callable that returns
that buffer through ``ResourceManager::deallocate<uint8_t>(data, AMS_HOST)``.
This pairs allocation and cleanup through the same AMS resource interface;
``delete``, ``delete[]``, ``free``, and smart pointers with default deleters must
not be used to release a message buffer.

``AMSMessage::getDeleter()`` returns an instance of that callable. Calling it
does not free memory or detach the buffer. A smart pointer stores the callable
and invokes it when its ownership ends. The deleter holds no reference to the
``AMSMessage``, so the owning pointer can outlive the message object.

During construction, an internal ``unique_ptr`` guards the buffer and releases
it automatically if serialization throws. Once construction succeeds, the
caller is responsible for adopting the buffer immediately. **Destroying an
AMSMessage does not free its buffer.**

For local processing, use a ``unique_ptr``. In these examples, ``id``, ``rank``,
``domain``, ``inputs``, and ``outputs`` are the caller's message arguments:

.. code-block:: cpp

    #include <memory>
    #include "wf/serialization.hpp"

    using ams::db::AMSMessage;
    using Buffer = std::unique_ptr<uint8_t, AMSMessage::AMSMessageDeleter>;

    AMSMessage message(id, rank, domain, inputs, outputs);
    Buffer buffer(message.data(), AMSMessage::getDeleter());
    // Process message.size() bytes through buffer.get().
    // Leaving scope releases the buffer through the AMS host allocator.

For asynchronous publication, use ``shared_ptr`` instead. This is the handoff
used by ``RMQInterface::publish``:

.. code-block:: cpp

    #include <memory>
    #include "wf/basedb.hpp"
    #include "wf/serialization.hpp"

    using ams::db::AMSMessage;

    AMSMessage message(id, rank, domain, inputs, outputs);
    std::shared_ptr<uint8_t> buffer(message.data(), AMSMessage::getDeleter());
    ams::db::PublishMessage record(buffer, message.size(), message.id());
    // The publisher retains copies of record while the frame is needed.
    // The last shared_ptr owner invokes the deleter.

Choose one adoption path for each allocation. To share an already adopted
buffer, copy its ``shared_ptr``; to change from unique to shared ownership,
move the ``unique_ptr`` into a ``shared_ptr``. Wrapping the same raw pointer
in two independent owners would cause a double free. ``data()`` keeps returning
the same address after adoption, and becomes dangling when the owner releases
the buffer. Copying or moving ``AMSMessage`` also copies that address without
creating an independent allocation or transferring ownership.

The deleter looks up the current ``AMS_HOST`` allocator when invoked; it does
not retain the allocator used at construction. Release outstanding buffers
before replacing the host allocator or shutting down its resource manager.

Coordinated upgrade
-------------------

1. Stop all producers writing the affected queues.
2. Drain legacy messages with the old readers.
3. Upgrade producers, workflow readers, and diagnostic tools together.
4. Resume readers and producers using v2.

These are deployment steps; installing or testing the codec does not drain,
purge, or otherwise operate on queues. A live broker is unnecessary for the
three focused tests: ``ctest --test-dir build --output-on-failure -R 'DB::SERIALIZATION_'``.
