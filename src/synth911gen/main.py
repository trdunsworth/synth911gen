#! /usr/bin/env python

import os
import random
import sys
from collections.abc import Set
from datetime import datetime, timedelta

import numpy as np
import ollama
import pandas as pd
from faker import Faker
from faker.providers import DynamicProvider
import questionary
from tqdm import tqdm

# Constants
MAX_RECORDS = 1000000
MAX_NAMES_PER_SHIFT = 20
MAX_DATE_RANGE_DAYS = 365
MORNING_HOUR_START = 6
MORNING_HOUR_END = 17
MIN_RECORDS = 10000

# Priority levels
PRIORITY_LOW = 4
PRIORITY_MEDIUM = 3
PRIORITY_HIGH = 2
PRIORITY_URGENT = 1

# Initialize Faker
fake = Faker("en_US")

law_problem_provider = DynamicProvider(
    provider_name="law_problem",
    elements=[
        ("TRAFFIC STOP", PRIORITY_MEDIUM),
        ("PARKING COMPLAINT", PRIORITY_LOW),
        ("DISORDERLY CONDUCT", PRIORITY_HIGH),
        ("SUSPICIOUS EVENT", PRIORITY_MEDIUM),
        ("MVC", PRIORITY_URGENT),
        ("POLICE INFORMATION", PRIORITY_LOW),
        ("ALARM COMMERCIAL", PRIORITY_HIGH),
        ("DOMESTIC VIOL", PRIORITY_URGENT),
        ("TRESPASSING", PRIORITY_MEDIUM),
        ("ASSIST CITIZEN", PRIORITY_LOW),
        ("PUBLIC SERVICE - LAW", PRIORITY_LOW),
        ("MENTAL HEALTH", PRIORITY_HIGH),
        ("NOISE COMPLAINT", PRIORITY_LOW),
        ("LARCENY", PRIORITY_HIGH),
        ("DISABLED MOTORIST", PRIORITY_MEDIUM),
        ("ALARM RESIDENTIAL", PRIORITY_HIGH),
        ("DRUG COMPLAINT", PRIORITY_HIGH),
        ("FLAG DOWN", PRIORITY_LOW),
        ("ASSAULT", PRIORITY_URGENT),
        ("GLA", 1),
    ],
)

fire_problem_provider = DynamicProvider(
    provider_name="fire_problem",
    elements=[
        ("FIRE ALARM", PRIORITY_URGENT),
        ("ELEVATOR", PRIORITY_MEDIUM),
        ("MVC AUTO", PRIORITY_HIGH),
        ("GAS LEAK", PRIORITY_URGENT),
        ("PUBLIC SERVICE - FIRE", PRIORITY_LOW),
        ("OUTSIDE FIRE", PRIORITY_HIGH),
        ("CO ALARM", PRIORITY_HIGH),
        ("RESIDENTIAL BUILDING FIRE", PRIORITY_URGENT),
        ("HIGHRISE BUILDING FIRE", PRIORITY_URGENT),
        ("COMMERCIAL BUILDING FIRE", PRIORITY_URGENT),
        ("ODOR OF SMOKE", PRIORITY_HIGH),
        ("APPLIANCE FIRE", PRIORITY_HIGH),
        ("LOCKOUT", PRIORITY_MEDIUM),
        ("ENTRAPMENT", PRIORITY_HIGH),
        ("MVC SCHOOL BUS", PRIORITY_HIGH),
        ("WIRES DOWN", PRIORITY_HIGH),
        ("HAZMAT", PRIORITY_URGENT),
        ("MVC MOTORCYCLE", PRIORITY_HIGH),
    ],
)

ems_problem_provider = DynamicProvider(
    provider_name="ems_problem",
    elements=[
        ("ALS EMERGENCY", PRIORITY_URGENT),
        ("BLS EMERGENCY", PRIORITY_HIGH),
        ("TROUBLE BREATHING ALS", PRIORITY_URGENT),
        ("FALL BLS", PRIORITY_HIGH),
        ("PUBLIC SERICE EMS", PRIORITY_LOW),
        ("CHEST PAIN ALS", PRIORITY_URGENT),
        ("CARDIAC ARREST ALS", PRIORITY_URGENT),
        ("ALTERED LOC ALS", PRIORITY_URGENT),
        ("UNCONSCIOUS ALS", PRIORITY_URGENT),
        ("HEART PROBLEMS ALS", PRIORITY_URGENT),
        ("SEIZURE ALS", PRIORITY_URGENT),
        ("STROKE ALS", PRIORITY_URGENT),
        ("INJURED PERSON BLS", PRIORITY_HIGH),
        ("BACK PAIN BLS", PRIORITY_HIGH),
        ("MENTAL HEALTH ALS", PRIORITY_HIGH),
        ("ASSAULT ALS", PRIORITY_URGENT),
        ("DIABETIC EMERGENCY ALS", PRIORITY_URGENT),
        ("OVERDOSE ALS", PRIORITY_URGENT),
        ("HEADACHE BLS", PRIORITY_HIGH),
        ("ALLERGIC REACTION ALS", PRIORITY_URGENT),
        ("PSYCHIATRIC EMERGENCY ALS", PRIORITY_HIGH),
    ],
)

class AddressProvider:
    def __init__(self, max_addresses: int = 2500):
        self.addresses: Set[str] = set()
        self.max_addresses = max_addresses
        self.fake = Faker("en_US")
        self._generate_initial_addresses()

    def _generate_initial_addresses(self):
        """Generate initial addresses to speed up generation"""
        while len(self.addresses) < min(1000, self.max_addresses):
            addr = self.fake.street_address()
            if addr not in self.addresses:
                self.addresses.add(addr)

    def get_address(self) -> str:
        """Get a unique address, generating new ones if needed"""
        if len(self.addresses) >= self.max_addresses:
            return random.choice(list(self.addresses))
        
        while True:
            addr = self.fake.street_address()
            if addr not in self.addresses:
                self.addresses.add(addr)
                return addr

class OllamaAddressProvider:
    """
    An address provider that uses a local Ollama instance to generate addresses.
    """
    def __init__(self, city: str, county: str, max_addresses: int = 2500):
        self.addresses: Set[str] = set()
        self.city = city
        self.county = county
        self.max_addresses = max_addresses
        self._generate_initial_addresses()

    def _generate_initial_addresses(self):
        """
        Generates addresses using Ollama.
        """
        try:
            prompt = f"Generate a list of {self.max_addresses} unique and valid street addresses in {self.city}, {self.county}. Only return the addresses, one per line."
            response = ollama.generate(model="llama2", prompt=prompt)
            addresses = response['response'].strip().split('\n')
            self.addresses = set(addresses)
        except Exception as e:
            print(f"Error connecting to Ollama: {e}")
            print("Falling back to Faker for address generation.")
            # Fallback to Faker if Ollama is not available
            faker_provider = AddressProvider(max_addresses=self.max_addresses)
            self.addresses = faker_provider.addresses

    def get_address(self) -> str:
        """
        Get a random address from the generated list.
        """
        if not self.addresses:
            # This can happen if Ollama fails and the fallback also has an issue.
            return Faker("en_US").street_address()
        return random.choice(list(self.addresses))

# Initialize address provider
address_provider = AddressProvider()

# Create DynamicProvider using the address provider
street_address_provider = DynamicProvider(
    provider_name="street_address",
    elements=[address_provider.get_address() for _ in range(1000)]  # Initial set
)

# TODO: Add the ability to switch the faker provider to a different locale.
# TODO: Hook this to a web interface to allow users to generate data on demand.


def generate_911_data(num_records=10000, start_date=None, end_date=None, num_names=8, address_provider=None):  # noqa: PLR0915
    """
    This function generates synthetic 911 dispatch data for a given number of records. This will output a CSV file with the generated data.
    The data includes various fields such as call_id, agency, event_time, day_of_year, week_no, hour, day_night, dow, shift, shift_part, problem, address, priority_number, call_taker, call_reception, dispatcher, queue_time, dispatch_time, phone_time, ack_time, enroute_time, on_scene_time, process_time, total_time and time stamps for various events.

    Args:
        num_records (int, optional): _description_. Defaults to 10000.

        TODO: Add the ability to switch the faker provider to a different locale.
        This will allow for generating data in different languages or formats based on the user's needs.

        This needs to be run with the following setup: python synth911gen.py -n 10000 -s 2024-01-01 -e 2024-12-31 -o computer_aided_dispatch.csv
    """  # noqa: E501

    def generate_names(num_names=8):
        """
        This function generates a list of random names using the Faker library. The number of names generated is determined by the num_names parameter.
        The names are generated in the format "Last, First". This function is used to create call_taker and dispatcher names for the generated data and conforms to the most commonly used formats.

        Args:
            num_names (int, optional): _description_. Defaults to 8.

        Returns:
            dictionary: This returns a dictionary with keys A, B, C, D and values as lists of names.
        """  # noqa: E501
        return [f"{fake.last_name()}, {fake.first_name()}" for _ in range(num_names)]

    call_taker_names = {key: generate_names(num_names) for key in ["A", "B", "C", "D"]}
    dispatcher_names = {key: generate_names(num_names) for key in ["A", "B", "C", "D"]}

    # Define the probabilities for each agency
    probabilities = [0.72, 0.17, 0.11]
    agencies = ["LAW", "EMS", "FIRE"]

    # Generate the agency column with the specified distribution
    agency_choices = np.random.choice(agencies, size=num_records, p=probabilities)

    # Map agency to prefix
    agency_prefix = {"LAW": "L", "EMS": "M", "FIRE": "F"}

    # Generate call_id column with agency-specific prefix
    call_ids_full = [
        f"25-{agency_prefix[agency]}{fake.bothify(text='######')}"
        for agency in agency_choices
    ]

    # Generate datetime column with random dates across 2024-2025
    # Set default start and end dates if not provided
    if start_date is None:
        start_date = "2024-01-01"
    if end_date is None:
        end_date = "2024-12-31"

    # Convert start_date and end_date to datetime objects
    start_date = datetime.strptime(start_date, "%Y-%m-%d")
    end_date = datetime.strptime(end_date, "%Y-%m-%d")

    # Validate date range
    if end_date <= start_date:
        raise ValueError("End date must be after start date")
    if (end_date - start_date).days > MAX_DATE_RANGE_DAYS:
        print("Warning: Generating data for more than a year may take a while")

    # Generate random datetimes within the specified range
    date_range = int((end_date - start_date).total_seconds())
    random_seconds = np.random.randint(0, date_range, size=num_records)
    datetimes_full = [
        start_date + timedelta(seconds=int(sec)) for sec in sorted(random_seconds)
    ]

    # Add progress bar for large datasets
    if num_records > MIN_RECORDS:
        print(f"Generating {num_records} records...")
        datetimes_full = list(tqdm(datetimes_full, total=num_records))

    random_seconds = np.random.randint(0, date_range, size=num_records)
    # Convert numpy integers to Python integers before using in timedelta
    datetimes_full = [
        start_date + timedelta(seconds=int(sec)) for sec in sorted(random_seconds)
    ]

    # Create DataFrame
    df_full = pd.DataFrame(
        {
            "call_id": call_ids_full,
            "agency": agency_choices,
            "event_time": datetimes_full,
        }
    )

    # Add day_of_year column
    df_full["day_of_year"] = df_full["event_time"].dt.dayofyear

    # Add week_no column
    df_full["week_no"] = df_full["event_time"].dt.isocalendar().week

    # Add hour column
    df_full["hour"] = df_full["event_time"].dt.hour

    # Add day_night column based on the hour column
    df_full["day_night"] = df_full["hour"].apply(
        lambda x: "DAY" if MORNING_HOUR_START <= x <= MORNING_HOUR_END else "NIGHT"
    )

    # Add dow column with the day of the week in 3-character format
    df_full["dow"] = df_full["event_time"].dt.strftime("%a").str.upper()

    # Define the function to determine the shift
    def determine_shift(row):  # noqa: PLR0911
        """
        This is a function to determine the shift based on the week number, day_night, and day of the week (dow).
        The function uses the following logic:
        - If the week number is even:
            - DAY on MON, TUE, FRI, SAT -> A
            - NIGHT on MON, TUE, FRI, SAT -> C
            - DAY on WED, THU, SUN -> B
            - NIGHT on WED, THU, SUN -> D
        - This mirrors an existing shift pattern employed by agencies that use a 12 hour shift schedule.

        Args:
            row (_type_): _description_

        Returns:
           string: This returns the shift based on the logic defined above.
        """  # noqa: E501
        # Even weeks
        if row["week_no"] % 2 == 0:
            if row["day_night"] == "DAY" and row["dow"] in ["MON", "TUE", "FRI", "SAT"]:
                return "A"
            elif row["day_night"] == "NIGHT" and row["dow"] in ["MON", "TUE", "FRI", "SAT"]:  # noqa: E501
                return "C"
            elif row["day_night"] == "DAY" and row["dow"] in ["WED", "THU", "SUN"]:
                return "B"
            elif row["day_night"] == "NIGHT" and row["dow"] in ["WED", "THU", "SUN"]:
                return "D"
        # Odd weeks
        elif row["day_night"] == "DAY" and row["dow"] in ["WED", "THU", "SUN"]:
            return "A"
        elif row["day_night"] == "NIGHT" and row["dow"] in ["WED", "THU", "SUN"]:
            return "C"
        elif row["day_night"] == "DAY" and row["dow"] in ["MON", "TUE", "FRI", "SAT"]:
            return "B"
        elif row["day_night"] == "NIGHT" and row["dow"] in ["MON", "TUE", "FRI", "SAT"]:
            return "D"

    # Apply the function to create the shift column
    df_full["shift"] = df_full.apply(determine_shift, axis=1)

    # Define the function to determine the shift_part
    def determine_shift_part(hour):
        """
        This determines how the shift is divided into parts based on the hour of the day. This breaks a 12-hour shift into 3 parts:

        Args:
            hour (int): This is the hour compoenent of the event_time datetime column.

        Returns:
            string: A descriptor of the shift part based on the hour.
        """  # noqa: E501
        if hour in [6, 7, 8, 9, 18, 19, 20, 21]:
            return "EARLY"
        elif hour in [10, 11, 12, 13, 22, 23, 0, 1]:
            return "MIDS"
        else:
            return "LATE"

    # Apply the function to create the shift_part column
    df_full["shift_part"] = df_full["hour"].apply(determine_shift_part)

    # Assign problem type based on agency
    def assign_problem(agency):
        """
        This function assigns a problem type and its priority based on the agency. It uses the Faker library to generate random problem types for each agency.

        Args:
            agency (string): This is the agency type (LAW, EMS, FIRE).

        Returns:
            tuple: A tuple containing (problem_type, priority_number)
        """  # noqa: E501
        if agency == "LAW":
            return fake.law_problem()
        elif agency == "FIRE":
            return fake.fire_problem()
        elif agency == "EMS":
            return fake.ems_problem()
        else:
            return None, None

    # Register the dynamic providers with Faker
    fake.add_provider(law_problem_provider)
    fake.add_provider(fire_problem_provider)
    fake.add_provider(ems_problem_provider)

    # Get both problem and priority from assign_problem
    df_full["problem"], df_full["priority_number"] = zip(*df_full["agency"].apply(assign_problem))  # noqa: E501

    # Add address column with a street address
    if address_provider:
        df_full["address"] = [address_provider.get_address() for _ in range(len(df_full))]
    else:
        # Fallback to default provider if none is provided
        default_provider = AddressProvider(max_addresses=num_records)
        df_full["address"] = [default_provider.get_address() for _ in range(len(df_full))]

    # Define a function to assign call_taker based on shift
    def assign_call_taker(shift):
        """
        This function assigns a call_taker based on the shift. It uses the Faker library to generate random names for each shift.

        Args:
            shift (string): This is the shift type (A, B, C, D).

        Returns:
            string: The name of the call_taker based on the shift.
        """  # noqa: E501
        return random.choice(call_taker_names[shift])

    # Apply the function to create the call_taker column
    df_full["call_taker"] = df_full["shift"].apply(assign_call_taker)

    # Define the probabilities for each call reception method
    probabilities_reception = [0.55, 0.20, 0.10, 0.10, 0.05]

    # Define the call reception categories
    reception_methods = ["E-911", "PHONE", "OFFICER", "TEXT", "C2C"]

    # Generate the call_reception column with the specified distribution
    df_full["call_reception"] = np.random.choice(
        reception_methods, size=len(df_full), p=probabilities_reception
    )

    # Define a function to assign dispatcher based on shift
    def assign_dispatcher(shift):
        """
        This function assigns a dispatcher based on the shift. It uses the Faker library to generate random names for each shift.
        
        Args:
            shift (string): This is the shift type (A, B, C, D).
        
        Returns:
            string: The name of the dispatcher based on the shift.
        """  # noqa: E501
        return random.choice(dispatcher_names[shift])

    # Apply the function to create the dispatcher column
    df_full["dispatcher"] = df_full["shift"].apply(assign_dispatcher)

    mu = 3.5
    sigma = 1.2

    # Generate queue time with lognormal distribution
    df_full["queue_time"] = np.random.lognormal(mean=mu, sigma=sigma, size=len(df_full)).astype(int)  # noqa: E501
    df_full["queue_time"] = (df_full["queue_time"] * 200 / df_full["queue_time"].mean()).astype(int)  # noqa: E501
    df_full["queue_time"] = df_full["queue_time"].clip(lower=0, upper=90)

    shape, scale = 3.0, 45.0
    df_full["dispatch_time"] = (np.random.chisquare(df=5, size=len(df_full)) * 2).astype(int)  # noqa: E501
    df_full["dispatch_time"] = df_full["dispatch_time"].clip(lower=5, upper=600)

    # Generate phone time with mixed distributions for variety
    # 80% of calls are fast (exponential distribution)
    # 20% of calls are slower (gamma distribution)
    fast_calls = np.random.exponential(scale=80, size=int(len(df_full) * 0.8))
    slow_calls = np.random.gamma(shape=2, scale=200, size=int(len(df_full) * 0.2))
    df_full["phone_time"] = np.concatenate([fast_calls, slow_calls]).astype(int)

    # ack_time describes the time from the first dispatch to the time the unit marks enroute  # noqa: E501
    shape, scale = 2.0, 30.0
    df_full["ack_time"] = np.random.gamma(shape, scale, size=len(df_full)).astype(int)
    df_full["ack_time"] = df_full["ack_time"].clip(lower=2, upper=40)

    # More varied enroute_time using gamma with different parameters
    shape, scale = 6.0, 70.0
    df_full["enroute_time"] = np.random.gamma(shape, scale, size=len(df_full)).astype(int)  # noqa: E501
    df_full["enroute_time"] = df_full["enroute_time"].clip(lower=300, upper=900)

    # More varied on_scene_time using gamma with heavy tail
    shape, scale = 3.0, 800.0
    df_full["on_scene_time"] = np.random.gamma(shape, scale, size=len(df_full)).astype(int)  # noqa: E501
    df_full["on_scene_time"] = df_full["on_scene_time"].clip(lower=300, upper=7200)

    # Add process_time column - sum of queue_time and dispatch_time
    df_full["process_time"] = df_full["queue_time"] + df_full["dispatch_time"]

    df_full["total_time"] = (
        df_full["queue_time"]
        + df_full["dispatch_time"]
        + df_full["ack_time"]
        + df_full["enroute_time"]
        + df_full["on_scene_time"]
    )

    # Time stamp for when call was sent to dispatch queue
    df_full["time_call_queued"] = df_full["event_time"] + pd.to_timedelta(
        df_full["queue_time"], unit="s"
    )

    # Time stamp for when call was dispatched to a unit
    df_full["time_call_dispatched"] = df_full["time_call_queued"] + pd.to_timedelta(
        df_full["dispatch_time"], unit="s"
    )

    # Time stamp for when unit acknowledged the call
    df_full["time_call_acknowledged"] = df_full[
        "time_call_dispatched"
    ] + pd.to_timedelta(df_full["ack_time"], unit="s")

    # Time stamp for when phone call was disconnected
    df_full["time_call_disconnected"] = df_full["event_time"] + pd.to_timedelta(
        df_full["phone_time"], unit="s"
    )

    # Time stamp for when unit arrived on scene
    df_full["time_unit_enroute"] = df_full["time_call_acknowledged"] + pd.to_timedelta(
        df_full["enroute_time"], unit="s"
    )

    # Time stamp for close of call
    df_full["time_call_closed"] = df_full["event_time"] + pd.to_timedelta(
        df_full["total_time"], unit="s"
    )

    # List all your datetime columns
    datetime_cols = [
        "event_time",
        "time_call_queued",
        "time_call_dispatched",
        "time_call_acknowledged",
        "time_call_disconnected",
        "time_unit_enroute",
        "time_call_closed",
    ]

    # Format each datetime column as 'MMMM-YY-DD HH:mm:ss'
    for col in datetime_cols:
        df_full[col] = df_full[col].dt.strftime("%Y-%m-%d %H:%M:%S")

    return df_full, call_taker_names, dispatcher_names

    # More varied on_scene_time using gamma with heavy tail
    shape, scale = 3.0, 800.0
    df_full["on_scene_time"] = np.random.gamma(shape, scale, size=len(df_full)).astype(
        int
    )
    df_full["on_scene_time"] = df_full["on_scene_time"].clip(lower=300, upper=7200)

    # Add process_time column - sum of queue_time and dispatch_time
    df_full["process_time"] = df_full["queue_time"] + df_full["dispatch_time"]

    df_full["total_time"] = (
        df_full["queue_time"]
        + df_full["dispatch_time"]
        + df_full["ack_time"]
        + df_full["enroute_time"]
        + df_full["on_scene_time"]
    )

    # Time stamp for when call was sent to dispatch queue
    df_full["time_call_queued"] = df_full["event_time"] + pd.to_timedelta(
        df_full["queue_time"], unit="s"
    )

    # Time stamp for when call was dispatched to a unit
    df_full["time_call_dispatched"] = df_full["time_call_queued"] + pd.to_timedelta(
        df_full["dispatch_time"], unit="s"
    )

    # Time stamp for when unit acknowledged the call
    df_full["time_call_acknowledged"] = df_full[
        "time_call_dispatched"
    ] + pd.to_timedelta(df_full["ack_time"], unit="s")

    # Time stamp for when phone call was disconnected
    df_full["time_call_disconnected"] = df_full["event_time"] + pd.to_timedelta(
        df_full["phone_time"], unit="s"
    )

    # Time stamp for when unit arrived on scene
    df_full["time_unit_enroute"] = df_full["time_call_acknowledged"] + pd.to_timedelta(
        df_full["enroute_time"], unit="s"
    )

    # Time stamp for close of call
    df_full["time_call_closed"] = df_full["event_time"] + pd.to_timedelta(
        df_full["total_time"], unit="s"
    )

    # List all your datetime columns
    datetime_cols = [
        "event_time",
        "time_call_queued",
        "time_call_dispatched",
        "time_call_acknowledged",
        "time_call_disconnected",
        "time_unit_enroute",
        "time_call_closed",
    ]

    # Format each datetime column as 'MMMM-YY-DD HH:mm:ss'
    for col in datetime_cols:
        df_full[col] = df_full[col].dt.strftime("%Y-%m-%d %H:%M:%S")

    return df_full, call_taker_names, dispatcher_names


def main():
    """
    Main entry point for the 911 data generator.
    
    Provides an interactive command line interface to:
    1. Prompt user for input parameters
    2. Generate 911 dispatch data
    3. Save the data to a CSV file
    4. Display summary statistics
    
    Raises:
        SystemExit: If there are any errors during data generation or file operations
    """
    try:
        num_records = questionary.text(
            'How many records would you like to generate?',
            default='10000',
            validate=lambda val: (
                val.isdigit() and 0 < int(val) <= MAX_RECORDS
            ) or f'Please enter a number between 1 and {MAX_RECORDS}'
        ).ask()

        use_ollama = questionary.confirm(
            'Do you want to use Ollama for address generation?',
            default=False
        ).ask()

        city = ""
        county = ""
        if use_ollama:
            city = questionary.text('Enter the city for address generation:').ask()
            county = questionary.text('Enter the county for address generation:').ask()

        start_date = questionary.text(
            'Enter start date (YYYY-MM-DD):',
            default='2024-01-01',
            validate=lambda val: datetime.strptime(val, '%Y-%m-%d') < datetime.now() or "Start date cannot be in the future"
        ).ask()

        end_date = questionary.text(
            'Enter end date (YYYY-MM-DD):',
            default='2024-12-31',
            validate=lambda val: datetime.strptime(val, '%Y-%m-%d') > datetime.strptime(start_date, '%Y-%m-%d') or "End date must be after start date"
        ).ask()

        num_names = questionary.text(
            'How many names would you like to generate per shift?',
            default='8',
            validate=lambda val: (
                val.isdigit() and 0 < int(val) <= MAX_NAMES_PER_SHIFT
            ) or f'Please enter a number between 1 and {MAX_NAMES_PER_SHIFT}'
        ).ask()

        output_file = questionary.text(
            'Enter the output file path:',
            default='computer_aided_dispatch.csv',
            validate=lambda val: os.path.splitext(val)[1] == '.csv' or 'Please enter a valid CSV file name'
        ).ask()

        # Initialize the address provider based on user input
        if use_ollama:
            address_provider_instance = OllamaAddressProvider(
                city=city,
                county=county,
                max_addresses=int(num_records)
            )
        else:
            address_provider_instance = AddressProvider(
                max_addresses=int(num_records)
            )

        # Generate data
        df_full, call_taker_names, dispatcher_names = generate_911_data(
            num_records=int(num_records),
            start_date=start_date,
            end_date=end_date,
            num_names=int(num_names),
            address_provider=address_provider_instance
        )

        # Handle output directory
        output_dir = os.path.dirname(answers['output_file'])
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)

        # Save to CSV
        df_full.to_csv(answers['output_file'], index=False)

        # Display results
        print(f"\nCSV file saved to {answers['output_file']}")
        print(f"Total records generated: {len(df_full)}")
        print("\nSummary Statistics for New Columns:")
        print(df_full[["phone_time", "process_time", "total_time"]].describe())
        print("\nCall Taker Names per Shift:")
        for shift, names in call_taker_names.items():
            print(f"Shift {shift}: {names}")
        print("\nDispatcher Names per Shift:")
        for shift, names in dispatcher_names.items():
            print(f"Shift {shift}: {names}")

    except ValueError as e:
        print(f"Error generating data: {e}")
        sys.exit(1)
    except OSError as e:
        print(f"Error creating output directory: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Error writing to CSV file: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
