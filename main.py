import logging

if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(level=logging.INFO)
    logging.info("Starting Uvicorn server...")
    uvicorn.run("src.client:app", host="127.0.0.1", port=8000, reload=True, log_level="info")