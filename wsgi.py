# WSGI entry for Vercel
# Vercel's Python builder can route requests to this file.
# We expose `app` for WSGI compatibility and provide a small serverless handler

from app import app

# Expose the Flask app as `app` / `application` so hosting platforms can find it.
application = app

# Some adapters expect `app`, some `application`. Provide both.
app = application

# Note: Vercel with WSGI may require `vercel-wsgi` package which adapts
# WSGI apps to Vercel serverless. We added `vercel-wsgi` to requirements.
# No additional code is necessary here; the deployment config will point
# Vercel to this file.
