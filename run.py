"""Start the web app.

    python run.py            http://localhost:5000, also reachable from a phone
                             on the same Wi-Fi at http://<this PC's IP>:5000
    python run.py --debug    auto-reload + Flask debugger, this PC only

The debugger lets anyone who can open the page run Python code, so debug
mode is bound to 127.0.0.1 and never exposed to the network.
"""

import argparse

from api.app import create_app

app = create_app()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Assignment Similarity Checker")
    parser.add_argument("--debug", action="store_true",
                        help="enable auto-reload and the debugger (localhost only)")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    host = "127.0.0.1" if args.debug else "0.0.0.0"
    app.run(host=host, port=args.port, debug=args.debug, threaded=True)
