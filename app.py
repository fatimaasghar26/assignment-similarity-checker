"""Entry point for hosting platforms such as Vercel.

Vercel looks for a Flask object named `app` in a file called app.py at the
project root. Locally, use `python run.py` instead (same app, plus a
development server).
"""

from api.app import create_app

app = create_app()
