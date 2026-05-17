import importlib
import platform
from pathlib import Path


REQUIRED_LIBRARIES = {
    "pandas": "pandas",
    "numpy": "numpy",
    "scikit-learn": "sklearn",
    "torch": "torch",
    "langchain": "langchain",
    "langchain-community": "langchain_community",
    "chromadb": "chromadb",
    "sentence-transformers": "sentence_transformers",
    "ragas": "ragas",
    "streamlit": "streamlit",
    "python-dotenv": "dotenv",
    "pytest": "pytest",
    "jupyter": "jupyter_core",
}


def get_version(module):
    return getattr(module, "__version__", "version not exposed")


def main():
    print(f"Python: {platform.python_version()}")
    assert tuple(map(int, platform.python_version_tuple()[:2])) >= (3, 10)

    for package_name, import_name in REQUIRED_LIBRARIES.items():
        module = importlib.import_module(import_name)
        print(f"{package_name}: {get_version(module)}")

    torch = importlib.import_module("torch")
    print(f"CUDA available: {torch.cuda.is_available()}")

    raw_data_dir = Path("data/raw")
    print(f"data/raw exists: {raw_data_dir.exists()}")
    assert raw_data_dir.exists()


def test_environment_smoke():
    main()


if __name__ == "__main__":
    main()
