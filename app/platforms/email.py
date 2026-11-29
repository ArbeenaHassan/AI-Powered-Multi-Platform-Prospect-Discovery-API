from app.platforms.base import ProfileAdapter
from app.schemas import Platform

# Email is not a profile host: this search surfaces pages that publish contact addresses.
ADAPTER = ProfileAdapter(Platform.EMAIL, (), r"", '"email" contact')
