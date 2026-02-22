from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import uvicorn

app = FastAPI(title="TradeBOTU Premium Dashboard")

BASE_DIR = Path(__file__).resolve().parent

# Mount static files
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

# Setup templates
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

@app.get("/")
async def live_trading(request: Request):
    return templates.TemplateResponse("live.html", {"request": request, "active": "live"})

@app.get("/backtest")
async def backtest(request: Request):
    return templates.TemplateResponse("backtest.html", {"request": request, "active": "backtest"})

@app.get("/analysis")
async def analysis(request: Request):
    return templates.TemplateResponse("analysis.html", {"request": request, "active": "analysis"})

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
