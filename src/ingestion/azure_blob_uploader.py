
import os
from pathlib import Path

from azure.identity import AzureCliCredential
from azure.storage.blob import BlobServiceClient


ACCOUNT_NAME = "stskysafedev"
CONTAINER_NAME = "raw-aircraft"


def upload_latest_snapshot():
    # Locate saved OpenSky snapshots
    files = sorted(Path("data/raw").glob("states_*.json"))

    if not files:
        print("No OpenSky JSON snapshots found.")
        return

    latest_file = files[-1]

    # Authenticate using your Azure CLI login
    credential = AzureCliCredential()

    account_url = (
        f"https://{ACCOUNT_NAME}.blob.core.windows.net"
    )

    service_client = BlobServiceClient(
        account_url=account_url,
        credential=credential
    )

    blob_client = service_client.get_blob_client(
        container=CONTAINER_NAME,
        blob=latest_file.name
    )

    # Upload the original JSON file
    with latest_file.open("rb") as data:
        blob_client.upload_blob(
            data,
            overwrite=False
        )

    print(f"Uploaded {latest_file.name}")
    print(f"Container: {CONTAINER_NAME}")


if __name__ == "__main__":
    upload_latest_snapshot()
