import requests

url = "http://127.0.0.1:8000/resources"
data = {"message": "I tired all the time and feel hopeless."}

response = requests.post(url, json=data)
print(response.json())
