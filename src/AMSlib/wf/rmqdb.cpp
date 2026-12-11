/*
 * Copyright 2021-2023 Lawrence Livermore National Security, LLC and other
 * AMSLib Project Developers
 *
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 */

#include <cstdint>

#include "wf/basedb.hpp"
#include "wf/serialization.hpp"

using namespace ams::db;

/**
 * AMSMessageInbound
 */

AMSMessageInbound::AMSMessageInbound(uint64_t id,
                                     uint64_t rId,
                                     std::string body,
                                     std::string exchange,
                                     std::string routing_key,
                                     bool redelivered)
    : id(id),
      rId(rId),
      body(std::move(body)),
      exchange(std::move(exchange)),
      routing_key(std::move(routing_key)),
      redelivered(redelivered) {};


bool AMSMessageInbound::empty() { return body.empty() || routing_key.empty(); }

bool AMSMessageInbound::isTraining()
{
  auto split = splitString(body, ":");
  return split[0] == "UPDATE";
}

std::string AMSMessageInbound::getModelPath()
{
  auto split = splitString(body, ":");
  if (split[0] == "UPDATE") {
    return split[1];
  }
  return {};
}

std::vector<std::string> AMSMessageInbound::splitString(std::string str,
                                                        std::string delimiter)
{
  size_t pos = 0;
  std::string token;
  std::vector<std::string> res;
  while ((pos = str.find(delimiter)) != std::string::npos) {
    token = str.substr(0, pos);
    res.push_back(token);
    str.erase(0, pos + delimiter.length());
  }
  res.push_back(str);
  return res;
}

/**
 * MessageQueue
 */

void MessageQueue::push(const PublishMessage& msg)
{
  std::lock_guard<std::mutex> lock(_mutex);
  _queue.push(msg);
}

bool MessageQueue::pop(PublishMessage& msg)
{
  std::lock_guard<std::mutex> lock(_mutex);
  if (_queue.empty()) return false;
  msg = _queue.front();
  _queue.pop();
  return true;
}

size_t MessageQueue::size()
{
  std::lock_guard<std::mutex> lock(_mutex);
  return _queue.size();
}

/**
 * MessagesBuffer
 */

bool MessagesBuffer::insert(const PublishMessage& msg)
{
  std::lock_guard<std::mutex> lock(_mutex);
  if (_msgs.count(msg.id) == 1) return false;
  _msgs[msg.id] = msg;
  return true;
}

void MessagesBuffer::erase(int id)
{
  std::lock_guard<std::mutex> lock(_mutex);
  _msgs.erase(id);
}

void MessagesBuffer::print()
{
  std::lock_guard<std::mutex> lock(_mutex);
  for ([[maybe_unused]] const auto& e : _msgs)
    AMS_DBG(MessagesBuffer,
            "Message [{}] (addr={},use_count={}, size={})",
            e.second.id,
            static_cast<void*>(e.second.dPtr.get()),
            e.second.dPtr.use_count(),
            e.second.size);
}

size_t MessagesBuffer::size()
{
  std::lock_guard<std::mutex> lock(_mutex);
  return _msgs.size();
}

/**
 * AMQPHandler
 */

void AMQPHandler::onDetached(AMQP::TcpConnection* /*connection*/)
{
  AMS_DBG(AMQPHandler, "Connection detached");
  // Signal reconnection if needed.
  if (reconnectCallback) reconnectCallback();
}

void AMQPHandler::onError(AMQP::TcpConnection* /*connection*/,
                          const char* message)
{
  AMS_WARNING(AMQPHandler, "Connection error: '{}'", message)
  if (reconnectCallback) reconnectCallback();
}

bool AMQPHandler::onSecuring(AMQP::TcpConnection* /*connection*/, SSL* ssl)
{
  // No TLS certificate provided
  if (_cacert.empty()) {
    AMS_DBG(AMQPHandler, "No TLS certificate. Bypassing.")
    return true;
  }

  ERR_clear_error();
  unsigned long err;
#if OPENSSL_VERSION_NUMBER < 0x10100000L
  int ret = SSL_use_certificate_file(ssl, _cacert.c_str(), SSL_FILETYPE_PEM);
#else
  int ret = SSL_use_certificate_chain_file(ssl, _cacert.c_str());
#endif
  if (ret != 1) {
    std::string error("openssl: error loading ca-chain () + from [");
    SSL_get_error(ssl, ret);
    if ((err = ERR_get_error())) {
      error += std::string(ERR_reason_error_string(err));
    }
    error += "]";
    AMS_WARNING(AMQPHandler, "{}", error)
    return false;
  } else {
    AMS_DBG(AMQPHandler, "Success logged with ca-chain")
    return true;
  }
}

bool AMQPHandler::onSecured(AMQP::TcpConnection* /*connection*/,
                            const SSL* /*ssl*/)
{
  AMS_DBG(AMQPHandler, "Secured TLS connection has been established")
  return true;
}

void AMQPHandler::onClosed(AMQP::TcpConnection* /*connection*/)
{
  AMS_DBG(AMQPHandler, "Connection closed")
}

void AMQPHandler::onReady(AMQP::TcpConnection* /*connection*/)
{
  AMS_DBG(AMQPHandler, "Connection established and ready")
}

void RMQInterface::publish(std::string& domain_name,
                           ArrayRef<AMSTensor> Inputs,
                           ArrayRef<AMSTensor> Outputs)
{
  CALIPER(CALI_MARK_BEGIN("STORE_RMQ");)
  AMS_DBG(RMQInterface,
          "[tag={}] storing {} inputs and {} outputs",
          _msg_tag,
          Inputs.size(),
          Outputs.size())

  AMSMessage msg(_msg_tag, _rId, domain_name, Inputs, Outputs);

  // TODO: we could simplify the logic here
  // AMSMessage could directly produce a shared ptr
  std::shared_ptr<uint8_t> ptr(msg.data(), AMSMessage::getDeleter());
  PublishMessage record(ptr, msg.size(), _msg_tag);
  _publishingManager->publish(record);

  _msg_tag++;
  CALIPER(CALI_MARK_END("STORE_RMQ");)
}
