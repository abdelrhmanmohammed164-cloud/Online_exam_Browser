# Entry point for the online server (gunicorn wsgi:app). Locally use: python3.14 server.py
import server

server.start()
app = server.app
