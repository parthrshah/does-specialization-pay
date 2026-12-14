# Live API demo (Dec 3, 2026, Claude Haiku 5.5)

Request (`POST /v1/plans`, `strategy=auto`, default policy before the main sweep):

> Please plan a 3-day trip for 2 people from Sacramento to Atlanta from March 14th to March 16th, 2022, with a budget of $3,000. We need an entire room and we would love some Italian food.

## Parsed request

```json
{
 "org": "Sacramento",
 "dest": "Atlanta",
 "days": 3,
 "visiting_city_number": 1,
 "dates": [
  "2022-03-14",
  "2022-03-15",
  "2022-03-16"
 ],
 "people_number": 2,
 "budget": 3000,
 "local_constraint": {
  "house_rule": null,
  "cuisine": [
   "Italian"
  ],
  "room_type": "entire room",
  "transportation": null
 }
}
```

## Route: `single` (cell `hard-3`)

default policy (no results loaded): single agent

## Automatic constraint check

Final pass: **False** · constraint satisfaction **90.9%**

| Constraint | Result |
|---|---|
| Within Current City | pass |
| Within Sandbox | pass |
| Reasonable City Route | pass |
| Diverse Restaurants | pass |
| Non-conf. Transportation | pass |
| Diverse Attractions | pass |
| Minimum Nights Stay | pass |
| Complete Information | pass |
| Budget | FAIL |
| Cuisine | pass |
| Room Type | pass |

## Plan

| Day | City | Transportation | Breakfast | Attraction | Lunch | Dinner | Accommodation |
|---|---|---|---|---|---|---|---|
| 1 | from Sacramento to Atlanta | Flight Number: F3510904, from Sacramento to Atlanta, Departure Time: 06:55, Arrival Time: 14:09 | - | - | - | - | Unique 2BR Apartment, Atlanta |
| 2 | Atlanta | - | Bimbos, Atlanta | Atlanta Botanical Garden, Atlanta; | Sizzler's Ranch, Atlanta | The Krib, Atlanta | Unique 2BR Apartment, Atlanta |
| 3 | from Atlanta to Sacramento | Flight Number: F3542376, from Atlanta to Sacramento, Departure Time: 17:53, Arrival Time: 20:36 | - | - | - | - | - |

## Usage

37,660 tokens (2,773 thinking) in 5 calls · $0.0044 including parsing · 27.03 s · stop reason `rounds`

The plan fails the budget constraint, and the API says so instead of hiding it.
