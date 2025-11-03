from fastapi import FastAPI
from sqladmin import Admin
from .views import AllPytorchAdmin
from all_app.db.models import AllPytorch
from all_app.db.database import engine


def setup_admin(app: FastAPI):
    admin = Admin(app, engine)
    admin.add_view(AllPytorchAdmin)