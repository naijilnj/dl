import requests

url = "https://raw.githubusercontent.com/naijilnj/dl/master/lab1.py"
response  = requests.get(url)

print(response.text)