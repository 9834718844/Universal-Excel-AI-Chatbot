
import requests
from getpass import getpass

account_id = input("Enter Cloudflare Account ID: ").strip()
api_token = input("Enter Cloudflare API Token: ").strip()

url = (
    f"https://api.cloudflare.com/client/v4/accounts/"
    f"{account_id}/ai/run/@cf/meta/llama-3.1-8b-instruct"
)

headers = {
    "Authorization": f"Bearer {api_token}",
    "Content-Type": "application/json"
}

payload = {
    "prompt": "Explain Excel automation in 3 simple sentences."
}

try:
    response = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=120
    )

    print("Status:", response.status_code)
    response.raise_for_status()

    result = response.json()
    print("\nCloud AI Response:")
    print(result["result"]["response"])

except Exception as e:
    print("Request failed:", e)
