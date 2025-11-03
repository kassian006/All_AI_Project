from pydantic_core.core_schema import model_field
from sqladmin import ModelView
from all_app.db.models import AllPytorch

class AllPytorchAdmin(ModelView, model=AllPytorch):
    name = "AllPytorch"  # Отображаемое имя в меню
    icon = "fa fa-home"  # Иконка (опционально)
    column_list = [AllPytorch.tenure]  # Поля для отображения
