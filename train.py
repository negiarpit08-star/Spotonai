"""Train from the downloaded Mendeley dataset or fall back to data/Training.csv."""
import json
from ml import train

if __name__ == "__main__":
    m = train()
    print("Model trained and saved to models/")
    print(json.dumps(m, indent=2))
    print(
        "\nNote: the Mendeley dataset is artificially generated. Training accuracy does not\n"
        "measure real-world medical accuracy."
    )
