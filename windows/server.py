"""Private backend lifetime owned by the Windows desktop process."""
import argparse
import json
import socket
import sys
import threading
from pathlib import Path

import uvicorn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ready-file', required=True, type=Path)
    args = parser.parse_args()
    from transiroyt.app import create_app
    server = uvicorn.Server(uvicorn.Config(create_app(), host='127.0.0.1', port=0,
                                           log_level='info', timeout_graceful_shutdown=15))
    # Keep the bound socket until uvicorn takes ownership; no free-port race.
    connection = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    connection.bind(('127.0.0.1', 0))
    args.ready_file.write_text(json.dumps({'port': connection.getsockname()[1]}), encoding='utf-8')

    def wait_for_owner():
        sys.stdin.buffer.read(1)
        server.should_exit = True

    threading.Thread(target=wait_for_owner, daemon=True).start()
    try:
        server.run(sockets=[connection])
    finally:
        connection.close()
        args.ready_file.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
