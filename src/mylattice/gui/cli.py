"""Command `mylattice-gui`: start the app on this computer and open it in the browser."""
import argparse
import socket


def free_port(start=5006, tries=50):
    for port in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("localhost", port))
                return port
            except OSError:
                continue
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="mylattice-gui", description="Interactive platform of mylattice (opens "
                                     "in your web browser; stop it with Ctrl+C in this window).")
    parser.add_argument("--port", type=int, default=None, help="port of the local server (default: the first free "
                                                               "one from 5006)")
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    parser.add_argument("--address", default="localhost", help="address to listen on (default localhost: only this "
                                                               "computer can connect)")
    args = parser.parse_args(argv)
    import panel as pn
    from .app import create_app
    port = args.port or free_port()
    origins = [f"localhost:{port}", f"127.0.0.1:{port}"]
    if args.address not in ("localhost", "127.0.0.1"):
        origins.append(f"{args.address}:{port}")
    print(f"mylattice GUI at http://localhost:{port}  (stop with Ctrl+C)")
    pn.serve({"mylattice": create_app}, port=port, address=args.address, websocket_origin=origins,
             show=not args.no_browser, title="mylattice", websocket_max_message_size=512 * 1024 * 1024,
             autoreload=False, verbose=False)


if __name__ == "__main__":
    main()
