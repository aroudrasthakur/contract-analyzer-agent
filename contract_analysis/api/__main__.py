"""Run the HTTP API: python -m contract_analysis.api"""

from __future__ import annotations

import uvicorn


def main() -> None:
    uvicorn.run(
        "contract_analysis.api.app:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )


if __name__ == "__main__":
    main()
