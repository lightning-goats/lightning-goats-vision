"""Read-only loopback WebSocket overlay. Serve the page and its stream on one port."""
from http import HTTPStatus
import threading

from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Response
from websockets.sync.server import serve


def run(args,resource,preview_delay=None, invalidated=None, *, updates=None):
    if updates is not None and invalidated is not None:
        def relay():
            invalidated.wait()
            updates.notify()
        threading.Thread(target=relay,daemon=True).start()
    paths = {"/stream":"/snapshot"}
    if args.demo:
        paths["/preview-stream"] = "/preview-snapshot"
    slots = threading.BoundedSemaphore(4)

    def process(ws,request):
        host = f"127.0.0.1:{args.port}"
        if request.headers.get_all("Host") != [host]:
            return ws.respond(HTTPStatus.FORBIDDEN,"Invalid host")
        if request.path in paths:
            if request.headers.get_all("Origin") != ["http://"+host]:
                return ws.respond(HTTPStatus.FORBIDDEN,"Invalid origin")
            return None
        status,headers,body = resource(request.path)
        if request.path == "/geometry":
            headers["X-Overlay-Updates"] = "websocket"
        headers["Connection"] = "close"
        return Response(status,HTTPStatus(status).phrase,Headers(headers),body)

    def stream(ws):
        if not slots.acquire(blocking=False):
            ws.close(1013,"Preview busy")
            return
        try:
            path = paths[ws.request.path]
            previous = None
            while True:
                # Take the version before sampling to catch a reset during send or pong.
                version = updates.version() if updates else None
                watching = invalidated is not None and not invalidated.is_set()
                _,_,body = resource(path)
                if body != previous:
                    # Bound unacknowledged work to one full update, then sample the latest.
                    ws.send(body or b"null",text=True)
                    if not ws.ping().wait(.35):
                        ws.close(1013,"Slow reader")
                        return
                    previous = body
                try:
                    wait = preview_delay(body) if preview_delay and path=="/preview-snapshot" else .1
                    if updates is not None:
                        updates.wait(version, wait)
                        wait = 0
                    elif watching and body:
                        if invalidated.wait(wait):
                            ws.send("null")
                            return
                        wait = 0
                    ws.recv(timeout=wait)
                except TimeoutError:
                    continue
                ws.close(1008,"Read only")
                return
        except ConnectionClosed:
            pass
        finally:
            slots.release()

    with serve(stream,"127.0.0.1",args.port,process_request=process,compression=None,
               max_size=1024,max_queue=1,open_timeout=3,close_timeout=.5,
               ping_interval=2,ping_timeout=2,server_header=None) as server:
        args.port = server.socket.getsockname()[1]
        print(f"Overlay http://127.0.0.1:{args.port}/"+("preview" if args.demo else ""),flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
