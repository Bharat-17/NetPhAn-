import requests
from bs4 import BeautifulSoup

def test_stp(smiles):
    print("Testing STP with SMILES:", smiles)
    url = "http://www.swisstargetprediction.ch/predict.php"
    payload = {'smiles': smiles, 'species': 'Homo sapiens'}
    
    session = requests.Session()
    response = session.post(url, data=payload)
    print("Final URL:", response.url)
    
    soup = BeautifulSoup(response.text, 'html.parser')
    scripts = soup.find_all('script')
    for s in scripts:
        if s.string and "jobid" in s.string.lower():
            print("Found script with jobid:")
            print(s.string)
            
    print("Check for meta refresh:")
    meta = soup.find('meta', attrs={'http-equiv': 'refresh'})
    if meta:
        print("Meta refresh found:", meta.get('content'))

test_stp("CC(=O)Oc1ccccc1C(=O)O")
