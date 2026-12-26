import os
import tempfile

# Isolate test data before the app reads its settings.
os.environ.setdefault("SWEETSPOT_DATA_DIR", tempfile.mkdtemp(prefix="sweetspot-test-"))
os.environ.setdefault("SWEETSPOT_DATABASE_URL", "")
