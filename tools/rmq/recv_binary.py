#!/usr/bin/env python3
# Copyright 2021-2023 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import argparse
import json
import os
import ssl
import sys

import pika

from ams.serialization import AMSMessage

# CA Cert, can be generated with (where $REMOTE_HOST and $REMOTE_PORT can be found in the JSON file):
#   openssl s_client -connect $REMOTE_HOST:$REMOTE_PORT -showcerts < /dev/null
#   2>/dev/null | sed -ne '/-BEGIN CERTIFICATE-/,/-END CERTIFICATE-/p' > rabbitmq-credentials.cacert

nbmsg = 0
all_messages = []
byte_received = 0


def get_rmq_connection(json_file):
    data = {}
    with open(json_file) as f:
        data = json.load(f)
    return data


def callback(ch, method, properties, body, args=None):
    global nbmsg, byte_received
    nbmsg += 1
    byte_received += len(body)
    try:
        msg = AMSMessage(body)
        domain, inputs, outputs = msg.decode()
    except ValueError as error:
        print(f"ERROR: Invalid AMS message: {error}", file=sys.stderr)
        # Skip this message and continue processing
        return
    print(
        f"[{nbmsg}] Received from exchange={method.exchange!r} routing_key={method.routing_key!r}\n"
        f"  [r{msg.mpi_rank}] {domain}: {len(body)} bytes, "
        f"inputs={inputs.shape}/{inputs.dtype}, outputs={outputs.shape}/{outputs.dtype}"
    )
    if inputs.size:
        all_messages.append(inputs)


def main(credentials: str, cacert: str, queue: str, n_msgs: int = None, timeout: int = None):
    conn = get_rmq_connection(credentials)
    if cacert is None:
        ssl_options = None
    else:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.verify_mode = ssl.CERT_REQUIRED
        context.check_hostname = False
        context.load_verify_locations(cacert)
        ssl_options = pika.SSLOptions(context)

    credentials = pika.PlainCredentials(conn["rabbitmq-user"], conn["rabbitmq-password"])
    cp = pika.ConnectionParameters(
        host=conn["service-host"],
        port=conn["service-port"],
        virtual_host=conn["rabbitmq-vhost"],
        credentials=credentials,
        ssl_options=ssl_options,
    )

    connection = pika.BlockingConnection(cp)
    channel = connection.channel()

    print(f"Connecting to {conn['service-host']} ...")

    # Warning:
    #   if no queue is specified then RabbitMQ will NOT hold messages that are not routed to queues.
    #   So in order to receive the message, the receiver will have to be started BEFORE the sender
    #   Otherwise the message will be lost.

    result = channel.queue_declare(queue=queue, exclusive=False)
    queue_name = result.method.queue
    print(f"Listening on queue {queue_name}")
    if timeout:
        print(f"Set timeout of {timeout} secs")

    print(" [*] Waiting for messages. To exit press CTRL+C")

    message_consumed = 0
    # Get ten messages and break out
    for method_frame, properties, body in channel.consume(queue_name, inactivity_timeout=timeout):
        if (method_frame, properties, body) == (None, None, None):
            print(f"Timed out after {timeout} seconds")
            break
        # Acknowledge the message
        channel.basic_ack(method_frame.delivery_tag)

        callback(channel, method_frame, properties, body, None)

        message_consumed += 1
        # if n_msgs is None, consume for ever
        if message_consumed == n_msgs:
            print(f"Consumed {message_consumed} messages")
            break

    # Cancel the consumer and return any pending messages
    requeued_messages = channel.cancel()
    if requeued_messages > 0:
        print(f"Requeued {requeued_messages} messages")

    # Close the channel and the connection
    channel.close()
    connection.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Tools that consumes AMS-encoded messages from RabbitMQ queue")
    parser.add_argument("-c", "--creds", help="Credentials file (JSON)", required=True)
    parser.add_argument("-t", "--tls-cert", help="TLS certificate file", required=False)
    parser.add_argument("-q", "--queue", help="Queue to listen to", required=True)
    parser.add_argument("-n", "--nmsgs", type=int, help="Max messages to consume", required=False, default=None)
    parser.add_argument(
        "--timeout", type=int, help="Numebr of seconds after which the consumer will timeout", default=10
    )

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    try:
        args = parse_args()
        main(credentials=args.creds, cacert=args.tls_cert, queue=args.queue, n_msgs=args.nmsgs, timeout=args.timeout)
    except KeyboardInterrupt:
        print("")
        print("Done")
        try:
            sys.exit(0)
        except SystemExit:
            os._exit(0)
