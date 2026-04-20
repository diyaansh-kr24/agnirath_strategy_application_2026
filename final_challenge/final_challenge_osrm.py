import requests
import csv
import math 

# queries OSRM for the driving route and saves coordinates
def get_route(start_long, start_lat, end_long, end_lat):
    url = f"http://router.project-osrm.org/route/v1/driving/{start_long},{start_lat};{end_long},{end_lat}?overview=full&geometries=geojson"
    
    response = requests.get(url)
    
    if response.status_code == 200:
        data = response.json()
        if data.get('code') == 'Ok':
            return data["routes"][0]["geometry"]["coordinates"]
            
    return None

route_coords = get_route(27.8276, -26.8115, 26.0753, -25.5369) # Sasolburg to Zeerust
if route_coords:
    with open('osrm_coordinates.csv', 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['longitude', 'latitude'])
        for coord in route_coords:
            writer.writerow(coord)
    print("Route coordinates saved to osrm_coordinates.csv")