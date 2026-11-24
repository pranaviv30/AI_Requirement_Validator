"""Production server entrypoint for ReqVerify using Waitress WSGI server."""

import logging
import os
import sys

from app import app
from database import init_db
from nlp_loader import warmup_models


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger("reqverify.production")

    host = os.environ.get("REQVERIFY_HOST", "127.0.0.1")
    port = int(os.environ.get("REQVERIFY_PORT", "5000"))
    threads = int(os.environ.get("REQVERIFY_THREADS", "4"))

    logger.info("Initializing database schema...")
    with app.app_context():
        init_db()

    logger.info("Warming up NLP models (spaCy & SentenceTransformers)...")
    warmup_models()

    try:
        from waitress import serve
        logger.info(
            "Starting ReqVerify production server on http://%s:%d (threads=%d)...",
            host,
            port,
            threads,
        )
        serve(app, host=host, port=port, threads=threads)
    except ImportError:
        logger.warning("Waitress not found. Falling back to built-in Flask server.")
        app.run(host=host, port=port, debug=False)


if __name__ == "__main__":
    main()
