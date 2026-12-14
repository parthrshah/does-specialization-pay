"""
core/prompts.py
===============
All prompts in one file, shared by the web app and the experiments.

Why one file: for a FAIR comparison, the single agent must receive the same
instructions as the team. The single agent's prompt is built from the same
building blocks that the team's final agent uses.

Templates use `$name` placeholders (Python's string.Template) instead of
{name}, because the prompts contain JSON examples with curly braces.
"""
from string import Template

# ---------------------------------------------------------------------------
# Output format shared by the team's final agent AND the single agent.
# The JSON summary comes FIRST so it survives even if the answer gets cut off.
# The plan checker (core/plan_checker.py) reads this JSON block.
# ---------------------------------------------------------------------------
FINAL_FORMAT = """
OUTPUT FORMAT (follow exactly):
1) First, a JSON summary inside a ```json code block with these keys:
   {"days": <int>, "cities": [<city names>], "origin": "<origin city>",
    "total_cost_usd": <number, full trip estimate incl. flights, hotels, food, transport>,
    "hotels": [<hotel names you used>], "transport": [<transport modes>]}
2) Then the full travel plan in Markdown with these sections:
   ## 1. Trip Summary
   ## 2. Flight Information
   ## 3. Hotel Suggestions
   ## 4. Weather Information
   ## 5. Day-by-Day Itinerary   (use one heading per day: ### Day 1, ### Day 2, ...)
   ## 6. Estimated Budget
   ## 7. Final Recommendations
RULES:
- Use exactly as many ### Day headings as the trip has days.
- Only recommend hotels that appear in the hotel data you were given.
- Respect every requirement in the request (budget, hotel rules, transport, food).
- Mention that live flight data may not include ticket prices.
"""

# ----------------------------- Flight agent ---------------------------------
FLIGHT_SYSTEM = "You are the Flight Agent in a travel-planning team. You only handle flights."
FLIGHT_USER = Template("""Trip request:
$query

Airport reference data (AviationStack, may be partial):
$airports

Airline reference data (AviationStack, may be partial):
$airlines
$feedback
Return ONLY a JSON object with these keys:
{"origin_city": "...", "origin_airport": "IATA code", "destination_airports": ["IATA codes"],
 "airlines": ["..."], "typical_duration_hours": <number>, "fare_range_usd": [<low>, <high>],
 "inter_city_transport": "...", "booking_advice": "..."}
If the data has no fares or durations, estimate them from general knowledge.""")

# ----------------------------- Hotel agent ----------------------------------
HOTEL_SYSTEM = "You are the Hotel Agent in a travel-planning team. You only handle hotels."
HOTEL_USER = Template("""Trip request:
$query

Hotel search results (Tavily), grouped by city:
$hotel_data
$feedback
Pick 2-3 hotels per city that fit the request (budget and hotel rules).
Use ONLY hotels that are named in the search results and copy the names exactly.
Return ONLY a JSON object:
{"hotels": [{"city": "...", "name": "...", "price_per_night_usd": <number or null>, "why": "..."}]}""")

# ----------------------------- Weather agent --------------------------------
WEATHER_SYSTEM = "You are the Weather Agent in a travel-planning team. You only handle weather."
WEATHER_USER = Template("""Trip request:
$query

Weather data (OpenWeather), grouped by city:
$weather_data
$feedback
Copy the temperatures and conditions from the data. Do not invent values.
Return ONLY a JSON object:
{"cities": [{"city": "...", "current_temp_c": <number>, "condition": "...",
             "outlook": "...", "travel_advice": "..."}]}""")

# ----------------------------- Itinerary agent ------------------------------
ITINERARY_SYSTEM = "You are the Itinerary Agent in a travel-planning team. You write the day-by-day plan."
ITINERARY_USER = Template("""Trip request:
$query

Flight agent output:
$flights

Hotel agent output:
$hotels

Weather agent output:
$weather
$feedback
Write a practical, budget-aware day-by-day itinerary.
Use exactly one heading per trip day: ### Day 1, ### Day 2, ...
Only use hotels from the hotel agent output. Respect every requirement in the request.""")

# ----------------------------- Final agent ----------------------------------
FINAL_SYSTEM = "You are the Final Response Agent. You combine the team's work into one travel plan."
FINAL_USER = Template("""Trip request:
$query

Flights:
$flights

Hotels:
$hotels

Weather:
$weather

Itinerary:
$itinerary
$feedback
$final_format""")

# ----------------------------- Single agent ---------------------------------
SINGLE_SYSTEM = ("You are a single travel-planning agent. You handle flights, hotels, weather, "
                 "the itinerary and the final plan all by yourself.")
SINGLE_USER = Template("""Trip request:
$query

=== TOOL DATA ===
Airport reference data (AviationStack):
$airports

Airline reference data (AviationStack):
$airlines

Hotel search results (Tavily):
$hotel_data

Weather data (OpenWeather):
$weather_data
=== END TOOL DATA ===

Plan the whole trip yourself.
$final_format""")

SINGLE_REVISE_USER = Template("""Trip request:
$query

=== TOOL DATA ===
Hotel search results (Tavily):
$hotel_data

Weather data (OpenWeather):
$weather_data
=== END TOOL DATA ===

Your previous plan:
$previous_plan

Check your previous plan carefully: number of days, every city, total budget,
hotel rules, transport and food requirements, and that hotels and weather match
the tool data. Fix every problem and output the COMPLETE improved plan.
$final_format""")

# ------------- Single agent, day by day (bridging experiment) --------------
SINGLE_SKELETON_USER = Template("""Trip request:
$query

=== TOOL DATA ===
Airport reference data (AviationStack):
$airports

Airline reference data (AviationStack):
$airlines

Hotel search results (Tavily):
$hotel_data

Weather data (OpenWeather):
$weather_data
=== END TOOL DATA ===

Plan the whole trip yourself. You will write the detailed day sections in later steps,
so in THIS step write every part of the format below EXCEPT the detailed days: under
"## 5. Day-by-Day Itinerary" give only a one-line outline per day ("Day N: city - main plan").
$final_format""")

SINGLE_DAYS_USER = Template("""Trip request:
$query

Your plan so far (summary, flights, hotels, weather, day outline, budget):
$skeleton

Now write the detailed itinerary for Day $start to Day $end of the $total-day trip.
Use exactly one heading per day: ### Day $start ... ### Day $end. Follow your outline and use only
the hotels you chose. Respect every requirement in the request on EVERY day, including food,
transport and hotel rules. Output only these day sections.""")

# ------------- RQ6 factorial (roles x output decomposition), Dec 14 2026 --------------
# The day-by-day prompts above end with an explicit "on EVERY day" instruction that the one-call
# single prompt lacks. These two one-call controls separate that wording from decomposition:
#   single_emph    = one-call single agent + the SAME sentence the day-by-day chunks receive
#   single_restate = one-call single agent that restates the daily rules under every day heading
#                    (moves the instruction next to its point of use; lines starting
#                    "Rules for today:" are ignored by the grader so they cannot satisfy a check)
EVERY_DAY_SENTENCE = ("Respect every requirement in the request on EVERY day, including food, "
                      "transport and hotel rules.")
# RQ11 (Amendment 8): one-call control that tells the agent that the departure day needs food too
LAST_DAY_SENTENCE = ("Every day from Day 1 to the final day must name at least one meal that follows the "
                     "food rule in the request. This includes the last day: add a meal before the departure.")
RESTATE_INSTRUCTION = ("Directly under every ### Day heading, first write one line that starts with "
                       "'Rules for today:' and restates every requirement from the request that applies "
                       "to that day (food, transport, hotel rules); then write the day so that it "
                       "follows them.")

# Pipeline with day-by-day itinerary writing (specialists + decomposition): the Itinerary Agent first
# outlines the days, then writes the detailed days a few per call (same wording as the single agent's
# day-by-day prompt); the Final Agent writes everything EXCEPT the detailed days; code assembles the plan.
ITINERARY_OUTLINE_USER = Template("""Trip request:
$query

Flight agent output:
$flights

Hotel agent output:
$hotels

Weather agent output:
$weather

Outline the day-by-day itinerary: exactly one line per trip day ("Day N: city - main plan").
You will write the detailed days in later steps. Only use hotels from the hotel agent output.""")

ITINERARY_DAYS_USER = Template("""Trip request:
$query

Flight agent output:
$flights

Hotel agent output:
$hotels

Weather agent output:
$weather

Your day outline:
$outline

Now write the detailed itinerary for Day $start to Day $end of the $total-day trip.
Use exactly one heading per day: ### Day $start ... ### Day $end. Follow your outline and use only
the hotels from the hotel agent output. Respect every requirement in the request on EVERY day, including food,
transport and hotel rules. Output only these day sections.""")

FINAL_FRAME_USER = Template("""Trip request:
$query

Flights:
$flights

Hotels:
$hotels

Weather:
$weather

Itinerary outline (the Itinerary Agent writes the detailed days separately):
$outline

Combine the team's work into the plan. In THIS step write every part of the format below EXCEPT the
detailed days: under "## 5. Day-by-Day Itinerary" give only the one-line outline per day.
$final_format""")


# RQ9 (same conversation, no context reset): the skeleton is the previous assistant turn, so the turn
# restates the request and gives the SAME instruction text as SINGLE_DAYS_USER.
SINGLE_CONV_DAYS_USER = Template("""Trip request:
$query

Now write the detailed itinerary for Day $start to Day $end of the $total-day trip.
Use exactly one heading per day: ### Day $start ... ### Day $end. Follow your outline and use only
the hotels you chose. Respect every requirement in the request on EVERY day, including food,
transport and hotel rules. Output only these day sections.""")


# ----------------------------- Supervisor (hub only) ------------------------
SUPERVISOR_SYSTEM = "You are the Supervisor of a travel-planning team. You decide which specialist works next."
SUPERVISOR_USER = Template("""Trip request:
$query

Work finished so far: $done
ALLOWED: $allowed

Choose which agent should work next. Return ONLY JSON: {"next": "<one name from ALLOWED>"}""")

REVIEW_SYSTEM = "You are the Supervisor of a travel-planning team. You review the team's final plan."
REVIEW_USER = Template("""Trip request:
$query

Team's final plan:
$plan

Check the plan against the request (days, cities, budget, hotel rules, transport, food).
If it is good, return {"action": "finish"}.
If one part needs work, return
{"action": "revise", "agent": "<flight_agent|hotel_agent|weather_agent|itinerary_agent>",
 "feedback": "<one clear sentence telling that agent what to fix>"}
Return ONLY JSON.""")


"""Fill a template. safe_substitute never crashes on a stray '$' in the data."""
def fill(template: Template, **values) -> str:
    return template.safe_substitute(**values)
