import asyncio
from pathlib import Path
from aiohttp import web
from transcribe import load_model, np

ROOT = Path(__file__).resolve().parent
engine = load_model()
lock = asyncio.Lock()


async def home(request):
    return web.FileResponse(ROOT / "index.html")


async def stream(request):
    ws = web.WebSocketResponse(max_msg_size=40000, receive_timeout=15)
    await ws.prepare(request)
    if lock.locked():
        await ws.send_json({"error": "Demo belegt. Bitte gleich erneut versuchen."})
        await ws.close()
        return ws
    async with lock:
        engine.reset()
        total = 0
        try:
            async with asyncio.timeout(150):
                await ws.send_json({"ready": True})
                async for msg in ws:
                    final = msg.type == web.WSMsgType.TEXT and msg.data == "end"
                    if final:
                        samples = np.empty(0, dtype="float32")
                    elif msg.type == web.WSMsgType.BINARY and len(msg.data) % 2 == 0 and len(msg.data) >= 320:
                        samples = np.frombuffer(msg.data, "<i2").astype("float32") / 32768
                    else:
                        break
                    total += len(samples)
                    if total > 16000 * 90:
                        await ws.send_json({"error": "Maximal 90 Sekunden."})
                        break
                    text = await asyncio.to_thread(engine.feed, samples, final)
                    await ws.send_json({"text": text, "seconds": total / 16000, "final": final})
                    if final:
                        break
        except (TimeoutError, ConnectionResetError):
            pass
        finally:
            engine.reset()
            await ws.close()
    return ws


app = web.Application()
app.add_routes([web.get("/", home), web.get("/stream", stream)])
if __name__ == "__main__":
    web.run_app(app, port=7860, access_log=None)
