import math
import random
import matplotlib.pyplot as plt
import numpy as np
from heapq import heappush, heappop
from enum import Enum
from scipy.stats import t, norm, expon

# enum class for the different server types
class ServerType(str, Enum):
    Firewall = "Firewall"
    HTTP = "HTTP"
    SMTP = "SMTP"
    Database = "Database"
    CloudStorage = "CloudStorage"

    # removes the need to call .value to get string representation of enum
    def __str__(self) -> str:
        return self.value

# class to make object instances of the different servers for state managing
class Server:
    def __init__(self, name: ServerType):
        self.name = name        # type of server (Firewall, HTTP, SMTP, Database, Storage)
        self.status = 'idle'    # status of server (busy or idle)
        self.n = 0              # number of packets (queue + service) within the context of one server (not whole system)
        self.n_lost = 0         # number of packets lost within the context of one server, due to finite system capacity
        self.queue = []         # FIFO queue (finite)
        self.arrival_times = [] # store arrival times in seperate structure to see if they arrived after warm-up (arrival_time, is_post_warmup?)
        self.busy_time = 0.0    # tracks total busy time of server (accumulates service time) for utilization calculation purposes
        self.packets_count = 0  # number of packets routed to a server and accepted (queue not full)

######################################################################################################################################################################################
# STEP 1: CUSTOM RANDOM VARIATE GENERATORS
######################################################################################################################################################################################
def custom_exponential(rate):
    """
    Generate an exponential random variate given rate (𝜆 or μ)
    using random.random()
    Formula: - (1 / 𝜆) * log(U), where U ~ Uniform(0, 1)
    :param rate: number of arrivals/services per unit of time
    :return: an exponentail random variate
    """
    u = random.random()
    return -(1 / rate) * math.log(u)

def custom_normal(mu, sigma):
    """
    Generate a Normal (Gaussian) random variate with mean mu and standard deviation sigma
    Uses the Box-Mullar transform
    """
    u1, u2 = random.random(), random.random()
    z = math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
    return mu + sigma * z

def custom_gamma(alpha, beta):
    """
    Generate a gamma random variate with shape alpha and scale beta
    Uses the Marsaglia and Tsang method for shape > 1
    """
    if alpha < 1:
        return custom_gamma(alpha + 1, beta) * (random.random() ** (1 / alpha))
    
    d = alpha - 1/3
    c = 1 / math.sqrt(9 * d)

    while True:
        x = custom_normal(0, 1)
        v = (1 + c * x) ** 3
        u = random.random()
        if x > -1/c and (u < (1 - 0.0331 * (x ** 4))) or (u < math.exp(-0.5 * x ** 2)):
            return d * v * beta

def custom_discrete_server() -> ServerType:
    """
    Compares U to the cumulative distribution of the different internal servers,
    where U ~ Uniform(0, 1). Uses inverse transform sampling for discrete variate generation
    Probabilities: HTTP (40%), SMTP (30%), Database (20%), Cloud Storage (10%)
    :return: a discrete random variate (a server type)
    """
    u = random.random()
    if 0 < u <= 0.4:
        return ServerType.HTTP
    elif 0.4 < u <= 0.7:
        return ServerType.SMTP
    elif 0.7 < u <= 0.9:
        return ServerType.Database
    elif 0.9 < u <= 1.0:
        return ServerType.CloudStorage
    
######################################################################################################################################################################################
# STEP 2: SIMULATION PARAMETERS
######################################################################################################################################################################################
DATA_SIZE               = 0.001                                                   # 1 KB packet size -> 0.001 MB
ARRIVAL_RATE_FIREWALL   = [400 / DATA_SIZE, 500 / DATA_SIZE, 600 / DATA_SIZE]     # packet arrivals per unit of time -> 400/500/600 MB/s | 1 packet=1 KB -> 400K/500K/600K pps (packets per second)
SERVICE_RATE_FIREWALL   = [800 / DATA_SIZE, 900 / DATA_SIZE, 1000 / DATA_SIZE]    # packet serviced per unit of time by Firewall -> 800/900/1000 MB/s | 1 packet=1 KB -> 800K/900K/1M pps
SERVICE_RATE_INTERNAL   = [300 / DATA_SIZE, 400 / DATA_SIZE, 500 / DATA_SIZE]     # packet serviced per unit of time by one of the internal servers (HTTP, SMTP, etc.) -> 300/400/500 MB/s | 1 packet=1 KB -> 300K/400K/500K pps
SYSTEM_CAPACITY         = 10                                                      # size of waiting room + 5 Servers, Firewall + 4 Internall Servers (queue size = 10 - 5 = 5)
M                       = 1_000_000                                               # simulation ends when 1 GB (or 1,000,000 KB) of packets have been completed

######################################################################################################################################################################################
# STEP 3: EVENT TYPES
######################################################################################################################################################################################
# events for first stage (firewall)
ARRIVAL_FIREWALL = 1          # arrival to firewall
START_SERVICE_FIREWALL = 2    # start service at firewall
DEPARTURE_FIREWALL = 3        # official departure from firewall, triggers arrival to one of the internal servers (HTTP, SMTP, Database, or Cloud Storage)

# events for second stage (internal server)
ARRIVAL_INTERNAL = 4          # arrival to internal server (HTTP, SMTP, Database, or Cloud Storage)
START_SERVICE_INTERNAL = 5    # start service at internal server
DEPARTURE_INTERNAL = 6        # departure from internal server (system exit)

######################################################################################################################################################################################
# STEP 4: SINGLE-RUN SIMULATION FUNCTION
######################################################################################################################################################################################
def run_simulation_infinite_system_capacity(idx_config=0):
    # --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    # Initialization
    # --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    clock       = 0.0                                                  # current simulation time
    servers     = {server: Server(server) for server in ServerType}    # dictionary of servers (Server class instances) / each server will manage its own state and variables
    sw          = 0.0                                                  # sum of waiting times in system (for response time)
    np          = 0.0                                                  # number of processed packets accumulated

    # for verification M/M/1
    np_firewall = 0.0                                                  # number of processed packets accumulated at the firewall level
    sw_firewall = 0.0                                                  # sum of waiting times in system at firewall level (for response time )                                          

    event_list  = []                                                   # min-heap of (event_time, event_type, server_type, arrival_time)

    # Schedule first arrival at Firewall node
    inter_t = custom_exponential(ARRIVAL_RATE_FIREWALL[idx_config])
    first_arrival_time = clock + inter_t
    heappush(event_list, (first_arrival_time, ARRIVAL_FIREWALL, None, None))

    # --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    # Main Simulation Loop
    #    (Runs until we finish serving 1 GB worth of packets where 1 packet is 1 KB or there are no more events)
    # --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    while True:
        # Check if there are any events left
        if not event_list:
            # No events: end simulation
            break

        # determine most imminent event (Pop the next event from the min-heap)
        event_time, event_type, server_type, arrival_time = heappop(event_list)
        clock = event_time  # advance clock to time of event

        # handle the event by type
        if event_type == ARRIVAL_FIREWALL:
            # Arrival at firewall node

            # (1) A new packet arrives (infinite population)
            servers[ServerType.Firewall].n += 1
            servers[ServerType.Firewall].queue.append(clock)

            # (2) Schedule the next arrival to Firewall
            inter_t = custom_exponential(ARRIVAL_RATE_FIREWALL[idx_config])
            next_arrival_time = clock + inter_t
            heappush(event_list, (next_arrival_time, ARRIVAL_FIREWALL, None, None))

            # (3) If server is idle, start service immediately
            if servers[ServerType.Firewall].status == 'idle':
                heappush(event_list, (clock, START_SERVICE_FIREWALL, ServerType.Firewall, None))
        
        elif event_type == START_SERVICE_FIREWALL:
            # Start service at firewall node

            if servers[ServerType.Firewall].queue:
                # (1) Remove a packet from the queue
                t_arrival = servers[ServerType.Firewall].queue.pop(0) # earliest arrival

                # (2) Determine the service time
                serv_t = custom_exponential(SERVICE_RATE_FIREWALL[idx_config])
                departure_time = clock + serv_t

                # (3) Update busy time statistic to track server utilization
                servers[ServerType.Firewall].busy_time += serv_t

                # (4) Update server status
                servers[ServerType.Firewall].status = 'busy'

                # (5) Schedule a DEPARTURE event
                #   propagate original arrival time to internal server to allow for response time calculation
                heappush(event_list, (departure_time, DEPARTURE_FIREWALL, ServerType.Firewall, t_arrival))

        elif event_type == DEPARTURE_FIREWALL:
            # Leave firewall node to go to next stage (internal server)

            # (1) One packet departs the system (infinite capacity)
            servers[ServerType.Firewall].n -= 1
            
            # (2) Update server status
            servers[ServerType.Firewall].status = 'idle'

            # add packet waiting times at firewall level
            np_firewall += 1
            waiting_time = clock - arrival_time
            sw_firewall += waiting_time

            # (3) Schedule arrival event at the next stage, internal server (make sure to track original arrival time)
            server_select: ServerType = custom_discrete_server()
            heappush(event_list, (clock, ARRIVAL_INTERNAL, server_select, arrival_time))

            # (4) If there are still packets waiting, start service immediately for Firewall
            if servers[ServerType.Firewall].n > 0:
                heappush(event_list, (clock, START_SERVICE_FIREWALL, ServerType.Firewall, None))

        elif event_type == ARRIVAL_INTERNAL:
            # Arrival at internal server

            # (1) A new packet arrives
            servers[server_type].n += 1
            servers[server_type].queue.append(arrival_time) # append arrival_time to track original time packet arrived to the system

            # (2) Schedule the next arrival
            # NOTHING HAPPENS (arrivals are fed by firewall)

            # (3) If server is idle, start service immediately
            if servers[server_type].status == 'idle':
                heappush(event_list, (clock, START_SERVICE_INTERNAL, server_type, None))
        
        elif event_type == START_SERVICE_INTERNAL:
            # start service at internal server

            if servers[server_type].queue:
                # (1) Remove a packet from the queue
                t_arrival = servers[server_type].queue.pop(0) # earliest arrival (this arrival is based on arrival time to system at the firewall level)

                # (2) Determine the service time
                serv_t = custom_exponential(SERVICE_RATE_INTERNAL[idx_config])
                departure_time = clock + serv_t

                # (3) Update busy time statistic
                servers[server_type].busy_time += serv_t

                # (4) Update server status
                servers[server_type].status = 'busy'

                # (5) Schedule a DEPARTURE event
                heappush(event_list, (departure_time, DEPARTURE_INTERNAL, server_type, t_arrival))
        
        elif event_type == DEPARTURE_INTERNAL:
            # packet leaves internal server (system exit)
            
            # (1) One packet departs the system
            servers[server_type].n -= 1
            
            # (2) Update server status
            servers[server_type].status = 'idle'

            # (3) Update statistics
            np += 1                             # accumulate number of packets processed
            waiting_time = clock - arrival_time # record waiting time customer spend in system
            sw += waiting_time                  # accumulate waiting times of customers in system (response time)

            # (4) check if the is the M-th completion => end service
            if np == M:
                break

            # (5) Still not M-th completion -> if there are still packets waiting, start service immediately for internal server
            if servers[server_type].n > 0:
                heappush(event_list, (clock, START_SERVICE_INTERNAL, server_type, None))

    # --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    # Report Generator
    # --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    if clock > 0:
        throughput = np / clock
    else:
        throughput = 0.0

    if np > 0:
        response_time = sw / np
    else:
        response_time = 0.0
    
    if np_firewall > 0:
        response_time_firewall = sw_firewall / np_firewall
    else:
        response_time_firewall = 0.0

    print("------------------------------------------------------------------------------------------")
    print(f"Simulation ended at the completion of service for the {M}-th packet.")
    print(f"Total time elapsed: {clock:.4f}")
    print(f"Number of completed processing times accumulated (np): {np}")
    print(f"Average response time (ms): {response_time*1000}")
    print(f"Average response time (ms) at Firewall: {response_time_firewall*1000}")
    print(f"Throughput (pps): {throughput:.4f}")
    for server in ServerType:
        utilization = 100.0 * (servers[server].busy_time / clock) if clock > 0 else 0.0
        print(f"Server '{servers[server].name}' utilization: {utilization:.2f}%")
    print("------------------------------------------------------------------------------------------\n")

def run_simulation(idx_config=0):
    """
    Runs the queueing simulation until the M-th packet finishes service and departs from internal server

    System Components
      - Firewall server which routes packets to internal servers probabilistically
      - 4 Internal servers (HTTP, SMTP, Database, Cloud Storage)
      - Each server has their own respective service rate
      - Queues are finite
      - Event types = ARRIVAL_FIREWALL, START_SERVICE_FIREWALL, DEPARTURE_FIREWALL, ARRIVAL_INTERNAL, START_SERVICE_INTERNAL, DEPARTURE_INTERNAL
      
    Existing System (Configuration)
      - Firewall Arrival Rate: 400 MB/s
      - Firewall Service Rate: 800 MB/s
      - Internal Server Service Rate: 300 MB/s

    Metrics Collected
      - Utilization: total busy time of server
      - Loss proportion (packets lost if server queue is full)
      - Response Time: mean waiting time of customers in system who receive service (from arrival at firewall to departure at internal server)
      - Throughput: rate of packets arriving successfully (not dropped) into the system and departing

    Returns:
      - clock: final simulation tim
      - np: how many customers have finished service (should be M on termination)
      - throughput: total packets served / total simulation time
      - avg_response_time: average time packet spent from arrival to final departure (total individual packet response times / total packets served)
      - response_times: list of individual response (waiting times in system) in the order they finished service 
      - servers_metrircs: dict of dicts representing metrics of each server (utilization %, packet loss %, distribution %)
    """
    # --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    # Initialization
    # --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    clock               = 0.0                                                  # current simulation time
    servers             = {server: Server(server) for server in ServerType}    # dictionary of servers (Server class instances) / each server will manage its own state and variables
    sw                  = 0.0                                                  # sum of waiting times in system (for response time)
    np                  = 0.0                                                  # number of processed packets accumulated                                                            

    event_list          = []                                                   # min-heap of (event_time, event_type, server_type, arrival_time)
    response_times      = []                                                   # record each packet's response time (waiting time in system) for "visual inspection" for observing the transient state
    inter_arrival_times = []                                                   # record first 10,000 inter-arrival times of packets for input analysis (histograms/qq plots)
    
    servers_metrics     = {                                                    # record each server's metrics (utilization, packet loss, packet distribution)
        server: {'utilization': 0.0, 'packet loss': 0.0, 'distribution': 0.0} for server in ServerType
    }

    # Schedule first arrival at Firewall node
    inter_t = custom_exponential(ARRIVAL_RATE_FIREWALL[idx_config])
    inter_arrival_times.append(inter_t)                                        # record inter arrival time of packet for input analysis
    first_arrival_time = clock + inter_t
    heappush(event_list, (first_arrival_time, ARRIVAL_FIREWALL, None, None))

    # --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    # Main Simulation Loop
    #    (Runs until we finish serving 1 GB worth of packets where 1 packet is 1 KB or there are no more events)
    # --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    while True:
        # Check if there are any events left
        if not event_list:
            # No events: end simulation
            break

        # determine most imminent event (Pop the next event from the min-heap)
        event_time, event_type, server_type, arrival_time = heappop(event_list)
        clock = event_time  # advance clock to time of event

        # handle the event by type
        if event_type == ARRIVAL_FIREWALL:
            # Arrival at firewall node

            # (1) A new packet arrives (infinite population)
            servers[ServerType.Firewall].n += 1
            if len(servers[ServerType.Firewall].queue) < SYSTEM_CAPACITY - 5:   # minus 5 because system capacity includes m (5) servers
                servers[ServerType.Firewall].packets_count += 1                 # accumulate number of packets routed to firewall
                servers[ServerType.Firewall].queue.append(clock)                # record arrival time in the queue
            else:
                servers[ServerType.Firewall].n_lost += 1                        # record lost customers when queue is full
                servers[ServerType.Firewall].n      -= 1                        # remove packet from firewall since dropped       

            # (2) Schedule the next arrival to Firewall
            inter_t = custom_exponential(ARRIVAL_RATE_FIREWALL[idx_config])
            if len(inter_arrival_times) < 10000:                                # record only the first 10,000
                inter_arrival_times.append(inter_t)                             # record inter arrival time of packet for input analysis
            next_arrival_time = clock + inter_t
            heappush(event_list, (next_arrival_time, ARRIVAL_FIREWALL, None, None))

            # (3) If server is idle, start service immediately
            if servers[ServerType.Firewall].status == 'idle':
                heappush(event_list, (clock, START_SERVICE_FIREWALL, ServerType.Firewall, None))
        
        elif event_type == START_SERVICE_FIREWALL:
            # Start service at firewall node

            if servers[ServerType.Firewall].queue:
                # (1) Remove a packet from the queue
                t_arrival = servers[ServerType.Firewall].queue.pop(0) # earliest arrival

                # (2) Determine the service time
                serv_t = custom_gamma(2, 1 / SERVICE_RATE_FIREWALL[idx_config])
                # serv_t = custom_exponential(SERVICE_RATE_FIREWALL[idx_config])
                departure_time = clock + serv_t

                # (3) Update busy time statistic to track server utilization (we add service time as that's how long server will be busy)
                servers[ServerType.Firewall].busy_time += serv_t

                # (4) Update server status
                servers[ServerType.Firewall].status = 'busy'

                # (5) Schedule a DEPARTURE event
                #   propagate original arrival time to internal server to allow for response time calculation
                heappush(event_list, (departure_time, DEPARTURE_FIREWALL, ServerType.Firewall, t_arrival))

        elif event_type == DEPARTURE_FIREWALL:
            # Leave firewall node to go to next stage (internal server)

            # (1) One packet departs the firewall system (finite capacity)
            servers[ServerType.Firewall].n -= 1
            
            # (2) Update server status
            servers[ServerType.Firewall].status = 'idle'

            # (3) Schedule arrival event at the next stage, internal server (make sure to track original arrival time)
            server_select: ServerType = custom_discrete_server()
            heappush(event_list, (clock, ARRIVAL_INTERNAL, server_select, arrival_time))

            # (4) If there are still packets waiting, start service immediately for Firewall
            if servers[ServerType.Firewall].n > 0:
                heappush(event_list, (clock, START_SERVICE_FIREWALL, ServerType.Firewall, None))

        elif event_type == ARRIVAL_INTERNAL:
            # Arrival at internal server

            # (1) A new packet arrives at internal server
            servers[server_type].n += 1
            if len(servers[server_type].queue) < SYSTEM_CAPACITY - 5:   # minus 5 because system capacity includes m (5) servers
                servers[server_type].packets_count += 1                 # accumulate number of packets routed to internal server
                servers[server_type].queue.append(arrival_time)         # append arrival_time to track original time packet arrived to the system (for response time calculation)
            else:
                servers[server_type].n_lost += 1                        # record lost customers when queue is full
                servers[server_type].n      -= 1                        # remove packet from internal server since dropped 

            # (2) Schedule the next arrival
            # NOTHING HAPPENS (arrivals are fed by firewall)

            # (3) If server is idle, start service immediately
            if servers[server_type].status == 'idle':
                heappush(event_list, (clock, START_SERVICE_INTERNAL, server_type, None))
        
        elif event_type == START_SERVICE_INTERNAL:
            # start service at internal server

            if servers[server_type].queue:
                # (1) Remove a packet from the queue
                t_arrival = servers[server_type].queue.pop(0) # earliest arrival (this arrival is based on arrival time to system at the firewall level and not internal server)

                # (2) Determine the service time
                serv_t = custom_gamma(2, 1 / SERVICE_RATE_INTERNAL[idx_config])
                # serv_t = custom_exponential(SERVICE_RATE_INTERNAL[idx_config])
                departure_time = clock + serv_t

                # (3) Update busy time statistic to track server utilization (we add service time as that's how long server will be busy)
                servers[server_type].busy_time += serv_t

                # (4) Update server status
                servers[server_type].status = 'busy'

                # (5) Schedule a DEPARTURE event (propagate arrival time to system at firewall for calculation)
                heappush(event_list, (departure_time, DEPARTURE_INTERNAL, server_type, t_arrival))
        
        elif event_type == DEPARTURE_INTERNAL:
            # packet leaves internal server (system exit)
            
            # (1) One packet departs the system
            servers[server_type].n -= 1
            
            # (2) Update server status
            servers[server_type].status = 'idle'

            # (3) Update statistics
            np += 1                             # accumulate number of packets processed
            waiting_time = clock - arrival_time # record waiting time customer spend in system
            sw += waiting_time                  # accumulate waiting times of customers in system (response time)

            response_times.append(waiting_time) # append waiting times of customers in system for plotting (check for transient state)

            # (4) check if the is the M-th completion => end service
            if np == M:
                break

            # (5) Still not M-th completion -> if there are still packets waiting, start service immediately for internal server
            if servers[server_type].n > 0:
                heappush(event_list, (clock, START_SERVICE_INTERNAL, server_type, None))

    # --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    # Report Generator
    # --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    if clock > 0:
        throughput = np / clock
    else:
        throughput = 0.0

    if np > 0:
        avg_response_time = sw / np
    else:
        avg_response_time = 0.0

    # calculate performance metrics (%) for servers
    for server in ServerType:
        utilization = 100.0 * (servers[server].busy_time / clock) if clock > 0 else 0.0
        packet_loss = 100.0 * (servers[server].n_lost / (servers[server].n_lost + np)) if np > 0 else 0.0
        
        # n_lost was added to denominator because lost packets are still part of the system (could've been routed to a server but then dropped)
        distribution = 100.0 * ((servers[server].packets_count) / (np + servers[server].n_lost)) if np > 0 else 0.0

        servers_metrics[server]['utilization'] = utilization
        servers_metrics[server]['packet loss'] = packet_loss
        servers_metrics[server]['distribution'] = distribution
    
    # print("------------------------------------------------------------------------------------------------")
    # print(f"Simulation ended at the completion of service for the {M}-th packet.")
    # print(f"Total time elapsed: {clock:.4f}")
    # print(f"Number of completed processing times accumulated (np): {np}")
    # print(f"Average response time (ms): {(avg_response_time * 1000):.8f}")
    # print(f"Throughput: {throughput:.4f}")
    # print("############################################")
    # for server in ServerType:
    #     utilization  = servers_metrics[server]['utilization'] 
    #     packet_loss = servers_metrics[server]['packet loss'] 
    #     distribution = servers_metrics[server]['distribution'] 
    #     print(f"Server '{server}' Utilization: {utilization:.2f}")
    #     print(f"Server '{server}' Packet Loss: {packet_loss:.2f}%")
    #     print(f"Server '{server}' Packet Distribution: {distribution:.2f}%")
    #     print("############################################")
    # print("------------------------------------------------------------------------------------------------\n")

    return clock, throughput, np, avg_response_time, response_times, servers_metrics, inter_arrival_times

def run_simulation_remove_transient(idx_config=0, WARM_UP=5000):
    """
    Similar to run_simulation(), but we 'ignore' data from [0, WARM_UP] where WARM_UP represents number of packets processing.
    That means:
      - We don't record busy times of servers for arrivals that occur before WARM_UP.
      - We don't record waiting times in system (response times) for arrivals that occur before WARM_UP.
      - We don't record packets processed as part of throughput calculation
      - We don't record packets that have been dropped (or lost) before processing 5000 customers

    Returns:
        - clock: final simulation time
        - np: how many customers have finished service (should be M on termination)
        - throughput: total packets served / total simulation time
        - avg_response_time: average time packet spent from arrival to final departure (total individual packet response times / total packets served
        - response_times: list of individual response (waiting times in system) in the order they finished service 
        - servers_metrircs: dict of dicts representing metrics of each server (utilization %, packet loss %, distribution %)
    """
    # --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    # Initialization
    # --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    clock            = 0.0                                               # current simulation time
    servers          = {server: Server(server) for server in ServerType} # dictionary of servers (Server class instances) / each server will manage its own state and variables
    np               = 0                                                 # number of processed packets accumulated
    total_ends       = 0                                                 # number of processed packets includes warm-up and post-warm-up  
    sw               = 0.0                                               # sum of waiting times in system (for response time)
    warm_up_end_time = 0.0                                               # time of when warm_up period has been reached (for area computation)                                                          

    is_post          = False                                             # flag for when we have finished warm_up period
   
    event_list       = []                                                # min-heap of (event_time, event_type, server_type, arrival_time)
    response_times   = []                                                # record each packet's response time (waiting time in system) for "visual inspection" for observing the transient state

    servers_metrics  = {                                                 # record each server's metrics (utilization, packet loss, packet distribution)
        server: {'utilization': 0.0, 'packet loss': 0.0, 'distribution': 0.0} for server in ServerType
    }

    # Schedule first arrival at Firewall node
    inter_t = custom_exponential(ARRIVAL_RATE_FIREWALL[idx_config])
    first_arrival_time = clock + inter_t
    heappush(event_list, (first_arrival_time, ARRIVAL_FIREWALL, None, None))

    # --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    # Main Simulation Loop
    #    (Runs until we finish serving 1 GB worth of packets where 1 packet is 1 KB or there are no more events)
    # --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    while True:
        # Check if there are any events left
        if not event_list:
            # No events: end simulation
            break

        # determine most imminent event (Pop the next event from the min-heap)
        event_time, event_type, server_type, arrival_time = heappop(event_list)
        clock = event_time  # advance clock to time of event

        # handle the event by type
        if event_type == ARRIVAL_FIREWALL:
            # Arrival at firewall node

            # (1) A new packet arrives (infinite population)
            servers[ServerType.Firewall].n += 1
            if len(servers[ServerType.Firewall].queue) < SYSTEM_CAPACITY - 5:       # minus 5 because system capacity includes m (5) servers
                servers[ServerType.Firewall].packets_count += 1                     # accumulate number of packets routed to firewall
                servers[ServerType.Firewall].arrival_times.append((clock, is_post)) # record arrival time and whether it is post warm-up
                servers[ServerType.Firewall].queue.append(len(servers[ServerType.Firewall].arrival_times) - 1) # record INDEX in the queue that references arrival_times[]
            else:
                if is_post:
                    servers[ServerType.Firewall].n_lost += 1                    # record lost customers when queue is full
                servers[ServerType.Firewall].n      -= 1                        # remove packet from firewall since dropped       

            # (2) Schedule the next arrival to Firewall
            inter_t = custom_exponential(ARRIVAL_RATE_FIREWALL[idx_config])
            next_arrival_time = clock + inter_t
            heappush(event_list, (next_arrival_time, ARRIVAL_FIREWALL, None, None))

            # (3) If server is idle, start service immediately
            if servers[ServerType.Firewall].status == 'idle':
                heappush(event_list, (clock, START_SERVICE_FIREWALL, ServerType.Firewall, None))
        
        elif event_type == START_SERVICE_FIREWALL:
            # Start service at firewall node

            if servers[ServerType.Firewall].queue:
                # (1) Remove a packet from the queue                  
                t_arrival_idx = servers[ServerType.Firewall].queue.pop(0) # earliest arrival INDEX
                t_arrival, arrived_after_warm_up = servers[ServerType.Firewall].arrival_times[t_arrival_idx] # earliest arrival 

                # (2) Determine the service time
                serv_t = custom_gamma(2, 1 / SERVICE_RATE_FIREWALL[idx_config])
                # serv_t = custom_exponential(SERVICE_RATE_FIREWALL[idx_config])
                departure_time = clock + serv_t

                # (3) Update busy time statistic to track server utilization (we add service time as that's how long server will be busy)
                if arrived_after_warm_up:
                    servers[ServerType.Firewall].busy_time += serv_t

                # (4) Update server status
                servers[ServerType.Firewall].status = 'busy'

                # (5) Schedule a DEPARTURE event
                #   propagate original arrival time to internal server to allow for response time calculation
                heappush(event_list, (departure_time, DEPARTURE_FIREWALL, ServerType.Firewall, (t_arrival, arrived_after_warm_up)))

        elif event_type == DEPARTURE_FIREWALL:
            # Leave firewall node to go to next stage (internal server)
            t_arrival, arrived_after_warm_up = arrival_time

            # (1) One packet departs the firewall system (finite capacity)
            servers[ServerType.Firewall].n -= 1
            
            # (2) Update server status
            servers[ServerType.Firewall].status = 'idle'

            # (3) Schedule arrival event at the next stage, internal server (make sure to track original arrival time)
            server_select: ServerType = custom_discrete_server()
            heappush(event_list, (clock, ARRIVAL_INTERNAL, server_select, (t_arrival, arrived_after_warm_up)))

            # (4) If there are still packets waiting, start service immediately for Firewall
            if servers[ServerType.Firewall].n > 0:
                heappush(event_list, (clock, START_SERVICE_FIREWALL, ServerType.Firewall, None))

        elif event_type == ARRIVAL_INTERNAL:
            # Arrival at internal server
            t_arrival, arrived_after_warm_up = arrival_time

            # (1) A new packet arrives at internal server
            servers[server_type].n += 1
            if len(servers[server_type].queue) < SYSTEM_CAPACITY - 5:   # minus 5 because system capacity includes m (5) servers
                servers[server_type].packets_count += 1                 # accumulate number of packets routed to internal server
                servers[server_type].arrival_times.append((t_arrival, is_post)) # append arrival_time to track original time packet arrived to the system (for response time calculation) and whether it is post-warm-up
                servers[server_type].queue.append(len(servers[server_type].arrival_times) - 1) # record INDEX in the queue that references arrival_times[]
            else:
                if arrived_after_warm_up:
                    servers[server_type].n_lost += 1                    # record lost customers when queue is full
                servers[server_type].n      -= 1                        # remove packet from internal server since dropped 

            # (2) Schedule the next arrival
            # NOTHING HAPPENS (arrivals are fed by firewall)

            # (3) If server is idle, start service immediately
            if servers[server_type].status == 'idle':
                heappush(event_list, (clock, START_SERVICE_INTERNAL, server_type, None))
        
        elif event_type == START_SERVICE_INTERNAL:
            # start service at internal server

            if servers[server_type].queue:
                # (1) Remove a packet from the queue
                t_arrival_idx = servers[server_type].queue.pop(0) # earliest arrival index
                t_arrival, arrived_after_warm_up = servers[server_type].arrival_times[t_arrival_idx] # earliest arrival (this arrival is based on arrival time to system at the firewall level and not internal server)

                # (2) Determine the service time
                serv_t = custom_gamma(2, 1 / SERVICE_RATE_INTERNAL[idx_config])
                # serv_t = custom_exponential(SERVICE_RATE_INTERNAL[idx_config])
                departure_time = clock + serv_t

                # (3) Update busy time statistic to track server utilization (we add service time as that's how long server will be busy)
                if arrived_after_warm_up:
                    servers[server_type].busy_time += serv_t

                # (4) Update server status
                servers[server_type].status = 'busy'

                # (5) Schedule a DEPARTURE event (propagate arrival time to system at firewall for calculation)
                heappush(event_list, (departure_time, DEPARTURE_INTERNAL, server_type, (t_arrival, arrived_after_warm_up)))
        
        elif event_type == DEPARTURE_INTERNAL:
            # packet leaves internal server (system exit)
            t_arrival, arrived_after_warm_up = arrival_time
            
            # (1) One packet departs the system
            servers[server_type].n -= 1
            total_ends += 1
            
            # (2) Update server status
            servers[server_type].status = 'idle'

            # (3) Record time of clock when we reach WARM_UP (3500th end) customers
            if not is_post and total_ends == WARM_UP:
                is_post = True
                warm_up_end_time = clock
                #print(f"Warm-up ended at {warm_up_end_time} after processing {WARM_UP} packets")

            # (4) Update statistics
            waiting_time = clock - t_arrival    # record waiting time customer spend in system
            if arrived_after_warm_up:
                np += 1                         # accumulate number of packets processed
                sw += waiting_time              # accumulate waiting times of customers in system (response time)

            response_times.append(waiting_time) # append waiting times of customers in system for plotting (check for transient state)

            # (5) check if the is the M-th completion => end service
            if np == M:
                break

            # (6) Still not M-th completion -> if there are still packets waiting, start service immediately for internal server
            if servers[server_type].n > 0:
                heappush(event_list, (clock, START_SERVICE_INTERNAL, server_type, None))

    # --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    # Report Generator
    # --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    # post-warm-up area => we also need total post-warm-up time if the simulation ended at 'clock'
    # but if clock < warm_up_end_time, that means we never even passed warm-up => everything is 0
    if not is_post: # If warm-up never finished, stats = 0
        return clock, 0.0, 0, 0.0, response_times, servers_metrics
    
    post_warm_time = clock - warm_up_end_time if clock > warm_up_end_time else 0.0
    
    if post_warm_time > 0:
        throughput = np / post_warm_time
    else:
        throughput = 0.0

    if np > 0:
        avg_response_time = sw / np
    else:
        avg_response_time = 0.0

    # calculate performance metrics (%) for servers
    for server in ServerType:
        utilization = 100.0 * (servers[server].busy_time / post_warm_time) if post_warm_time > 0 else 0.0
        packet_loss = 100.0 * (servers[server].n_lost / (servers[server].n_lost + np)) if np > 0 else 0.0
        
        # n_lost was added to denominator because lost packets are still part of the system (could've been routed to a server but then dropped)
        distribution = 100.0 * ((servers[server].packets_count) / (np + servers[server].n_lost)) if np > 0 else 0.0

        servers_metrics[server]['utilization'] = utilization
        servers_metrics[server]['packet loss'] = packet_loss
        servers_metrics[server]['distribution'] = distribution
    
    # print("------------------------------------------------------------------------------------------------")
    # print(f"Simulation ended at the completion of service for the {M}-th packet.")
    # print(f"Total time elapsed: {clock:.4f}")
    # print(f"Number of completed processing times accumulated (np): {np}")
    # print(f"Average response time (ms): {(avg_response_time * 1000):.8f}")
    # print(f"Throughput: {throughput:.4f}")
    # print("############################################")
    # for server in ServerType:
    #     print(f"Server '{server}' Utilization: {utilization:.2f}")
    #     print(f"Server '{server}' Packet Loss: {packet_loss:.2f}%")
    #     print(f"Server '{server}' Packet Distribution: {distribution:.2f}%")
    #     print("############################################")
    # print("------------------------------------------------------------------------------------------------\n")

    return clock, throughput, np, avg_response_time, response_times, servers_metrics, []

######################################################################################################################################################################################
# STEP 5: MAIN: Multiple Runs + Confidence Intervals + Visual Inspection
######################################################################################################################################################################################
def compare_histogram_to_exponential(data):
    """
    Plots two histograms side-by-side for visual input analysis of inter-arrival times:
      - Left plot uses a large number of bins to help determine if the data is continuous.
      - Right plot uses fewer bins and overlays a Maximum Likelihood Estimated (MLE) exponential PDF 
        to assess the distributional shape.

    :param data: list of generated exponential random variates.
    :return: None
    """

    # Left Plot (large number of bins) -> check for continuity
    num_bins  = round(math.sqrt(len(data))) # Rule-of-thumb: sqrt(n)

    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(16, 8)) # 1 rows, 2 column
    fig.suptitle("Histogram of Generated Inter-Arrival Times for Input Analysis", fontsize=14)

    axes[0].hist(data, bins=num_bins, color='blue', edgecolor='black')
    axes[0].set_xlabel("Value")
    axes[0].set_ylabel("Frequency")
    axes[0].set_title(f"Histogram ({num_bins} Bins, Continuity Check)")

    # Right Plot (smaller number of bins) -> check for shape (with fitted exponential PDF)
    num_bins = min(20, num_bins // 2)

    # MLE for exponential
    loc, scale = expon.fit(data) # estimate parameters
    rX = np.linspace(min(data), max(data), len(data))
    rP = expon.pdf(rX, loc=loc, scale=scale)

    axes[1].hist(data, bins=num_bins, color='blue', edgecolor='black', density=True)
    axes[1].plot(rX, rP, 'r--', label='Fitted Exponential')
    axes[1].set_xlabel("Value")
    axes[1].set_ylabel("Density")
    axes[1].legend()
    axes[1].set_title(f"Histogram with Fit ({num_bins} Bins, Shape Check)")

    plt.tight_layout()
    plt.show()

def plot_qq_exponential_fit(data):
    """
    Generate a Q-Q plot comparing empirical quantiles to theoretical quantiles for an exponential distribution.
    
    :param data: list of generated exponential random variates
    :return: None
    """
    mean_ = np.mean(data)   # estimate mean from data
    
    theoretical_quantiles = np.linspace(0.01, 0.99, len(data))             # Generate values to be converted to selected distribution quantiles
    model_quantiles = expon.ppf(theoretical_quantiles, scale=mean_)  # Convert values to binomial quantiles using ppf (inverse CDF)

    sorted_data = np.sort(data) # Sort the experiment data to compute empirical quantiles

    plt.figure(figsize=(10, 6))
    plt.scatter(model_quantiles, sorted_data, label="Data vs Exponential Model", alpha=0.5)
    plt.plot(model_quantiles, model_quantiles, 'r--', label='45-degree Reference Line')
    plt.xlabel("Theoretical Quantiles (Exponential)")
    plt.ylabel("Empirical Quantiles (Experiment Data)")
    plt.title("Q-Q Plot: Comparison of Experiment Data to Exponential Distribution")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

def report_simulation_performance(num_runs, WARM_UP, idx_config, include_transient):
    """
    Run a simulation multiple times (independent replications) and collect performance metrics. 
    Optionally includes or excludes transient phase

    :param num_runs: number of simulation replications
    :param WARM_UP: number of served packets to exclude from data collection 
    :param idx_config: index of the configuration to run (configuration number)
    :param include_transient: flag if True, includes transient data, otherwise, excludes it
    :return: tuple containing average response times, throughput, server utilizations, and time series of response times across all replications
    """
    results_rt_mean               = []   # store final avg system response time for each run
    results_throughput            = []   # store final throughput (rate of processing packets) for each run
    results_utilizations          = {    # store final utilizations of each server in each run
        server: [] for server in ServerType
    }  
    response_time_series_all_runs = []   # store each run's system response time series to do a "visual inspection"  

    # seed always starts at 0 for reproducibility
    random.seed(0)
    
    print(
        f"\n--- SIMULATION RESULTS ACROSS THE {num_runs} RUNS ({f"W/ TRANSIENT" if include_transient else f"W/O TRANSIENT W/ WARM-UP {WARM_UP}"}) ---")
    for run_idx in range(num_runs):
        # different seeds for each run (multiplied by 30 to avoid successive seeds - reduce correlation)
        seed_ = (run_idx + idx_config * num_runs) * 30
        random.seed(seed_)

        _, throughput, _, avg_response_time, response_times, servers_metrics, _ = run_simulation(idx_config) if include_transient else run_simulation_remove_transient(idx_config, WARM_UP)
        
        results_rt_mean.append(avg_response_time * 1000)   # convert to ms
        results_throughput.append(throughput * DATA_SIZE)  # convert to Mbps (DATA_SIZE = 0.001 MB = 1 KB => pps * MB = Mbps)
        response_time_series_all_runs.append(response_times)

        print(f"\nRUN {run_idx + 1} W/ SEED {seed_}")
        print("-" * 75)
        print(f"Average Response Time: {avg_response_time * 1000:.8f} ms")
        print(f"Throughput:            {throughput * DATA_SIZE:.4f} Mbps")
        print("-" * 75)
        for server in ServerType:
            utilization = servers_metrics[server]['utilization']
            packet_loss = servers_metrics[server]['packet loss']
            distribution = servers_metrics[server]['distribution']

            results_utilizations[server].append(utilization)

            print(f"\n[Server {server}]")
            print(f"Utilization : {utilization:.2f}%")
            print(f"Packet Loss : {packet_loss:.2f}%")
            print(f"Distribution: {distribution:.2f}%")
        print("-" * 75)
    
    return results_rt_mean, results_throughput, results_utilizations, response_time_series_all_runs

def compute_running_average(values):
    """
    Given a list of values, return the running-average list.
    running_avg[i] = (values[0] + ... + values[i]) / (i+1).
    
    :param values: a list of values (waiting times or system size)
    :return: a list containing the running averages
    """
    if not values: 
        return []   # return empty list if input is empty

    run_avg = []
    csum = 0.0
    for i, val in enumerate(values):
        csum += val
        run_avg.append(csum / (i+1))
    return run_avg

def critical_value(confidence_level, df, include_runs=True):
    """
    Get the critical value for confidence level (two-tailed), with df degrees of freedom, based on sample size
    
    :param confidence_level: confidence level (1 - alpha) in the range of (0, 1)
    :param df: degrees of freedom (# replications - 1)
    :return: a critical value (can be from t-table or z-table depending on sample size) 
    """
    alpha = 1 - confidence_level

    if include_runs:
        print(
            f"\n--- CRITICAL VALUE ({confidence_level * 100:.1f}%) FOR {df+1} RUNS ---")
    if df+1 < 30:   # sample size below 30, use t-table
        # Two-tailed test: divide alpha by 2
        critical = t.ppf(1 - (alpha/2), df)
        print(
            f"Critical t-value for {confidence_level * 100:.1f}% confidence with {df} degrees of freedom: {critical}")
    else:           # sample size above 30, use normal Z-table
        # Two-tailed test: divide alpha by 2
        critical = norm.ppf(1 - (alpha/2))
        print(
            f"Critical z-value for {confidence_level * 100:.1f}% confidence with {df} degrees of freedom: {critical}")

    return critical

def compute_ci(data, critical_value):
    """
    Computes the confidence interval for the given data using critical value
    
    :param data: a list of observations that corresponds to a specific performance metric
    :param critical_value: critical value that corresponds to a certain confidence level and degrees of freedom from a distribution (t-distribution or normal-distribution)
    :return: Returns the mean, lower bound, upper bound, and margin of error 
    """
    mean_ = np.mean(data)
    stdev_ = np.std(data, ddof=1) if len(data) > 1 else 0.0   # can't calculate std_dev for a list with only 1 element
    n_ = len(data)
    halfwidth = critical_value * (stdev_ / math.sqrt(n_)) if n_ > 1 else 0.0 # margin of error (ME)
    return mean_, mean_ - halfwidth, mean_ + halfwidth, halfwidth, n_

def report_simulation_confidence_interval(results_rt_mean, results_throughput, results_utilizations, num_runs, include_transient=True):
    """
    Compute and print 95% confidence intervals for avg response time, throughput, and server utilization metrics.

    :param results_rt_mean: list of average response times (ms) for each run
    :param results_throughput: list of throughput values (Mbps) for each run
    :param results_utilizations: dictionary of each server type with lists of utilizations for each run
    :param num_runs: number of simulation runs (replications)
    :param include_transient: flag if True, includes transient data, otherwise, excludes it
    :return: None
    """
    t_value = critical_value(0.95, num_runs-1)

    rt_mean_avg, rt_mean_low, rt_mean_high, rt_mean_halfwidth, rt_mean_n = compute_ci(results_rt_mean, t_value)
    thpt_avg, thpt_low, thpt_high, thpt_halfwidth, thpt_n = compute_ci(results_throughput, t_value)

    ci_results = {
        'rt_mean': {
            'low': rt_mean_low,
            'high': rt_mean_high,
        },
        'throughput': {
            'low': thpt_low,
            'high': thpt_high,
        },
        'utilization': {}
    }

    print(f"\n--- CONFIDENCE INTERVALS (95%) ACROSS THE {num_runs} RUNS ({'W/ TRANSIENT' if include_transient else 'W/O TRANSIENT'}) ---")
    print(f"Mean Avg Response Time (ms) : {rt_mean_avg:.8f} ± {rt_mean_halfwidth:.8f} | CI=({rt_mean_low:.8f}, {rt_mean_high:.8f}) | N={rt_mean_n}")
    print(f"Mean Throughput (Mbps)      : {thpt_avg:.4f} ± {thpt_halfwidth:.4f} | CI=({thpt_low:.4f}, {thpt_high:.4f}) | N={thpt_n}\n")

    for server in ServerType:
        utilization = results_utilizations[server]
        util_avg, util_low, util_high, util_halfwidth, util_n = compute_ci(utilization, t_value)

        ci_results['utilization'][server] = {
            'low': util_low,
            'high': util_high,
        }

        print(f"[{server.name}] Utilization (%): {util_avg:.2f} ± {util_halfwidth:.2f} | CI=({util_low:.2f}, {util_high:.2f}) | N={util_n}")
    print("-" * 75)

    return ci_results

def plot_response_time_series(response_time_series_all_runs, num_runs, idx_config=0):
    """
    Plots the running average of response times in system for all runs in 1 plot
    
    :param response_time_series_all_runs: a 2D list which contains the response times for each run
    :param num_runs: number of simulation runs (independent replications)
    :return: None
    """
    # Combined plot of running averages of system response times for easier visualization (transient analysis)
    fig, ax = plt.subplots(figsize=(12, 6))

    for run_idx in range(num_runs):
        rt_list = response_time_series_all_runs[run_idx]
        running_avg = compute_running_average(rt_list)
        x_vals = range(1, len(running_avg) + 1)

        # Plot each run's curve on the same axes
        ax.plot(x_vals, running_avg, label=f"Run {run_idx+1}")

    # Add a title and labels for the single axes
    ax.set_title(f"All Runs - Running Average of Response Times (Config {idx_config + 1})")
    ax.set_xlabel("Packet Index (End of Process)")
    ax.set_ylabel("Response Time (Running Avg) (s)")
    ax.grid(True)
    ax.set_xlim(-1000, 20_000)    # limit on x-axis to better visualize when warm-up period (transient state) ends
    ax.legend(loc="lower right")

    plt.tight_layout()
    plt.show()

def bonferroni_approach_comparison(system_one_metric, n1,  system_two_metric, n2, num_comparisons, family_wise_confidence_level=0.95):
    """
    Applies the bonferroni approach to compare 3 system configurations

    :param system_one: list of observations for a performance metric from system 1
    :param n1: number of observations/replications for system 1
    :param system_two: list of observations for a performance metric from system 2
    :param n2: number of observations/replications for system 2
    :param family_wise_confidence_level:  desired overall confidence level (e.g., 0.95 for 95%)
    :param num_comparisons: total number of pair-wise system comparisons (must be more than 2)
    :return: lower and upper bounds of the confidence interval, and individual confidence level
    """
    if num_comparisons < 2:
        raise ValueError("Bonferroni requires at least two comparisons.")

    alpha_total = 1 - family_wise_confidence_level
    alpha_j     = alpha_total / num_comparisons # alpha j (individual comparison confidence interval) = 0.05 / number of comparisons
    individual_confidence_level = 1 - alpha_j   # each individual CI is 1 - alpha j
    
    df = n1 + n2 - 2                            # num replications per system => each pairwise comparison has (n1 + n2 - 2)
    t_value = critical_value(individual_confidence_level, df, include_runs=False)

    # SYSTEM 2 vs SYSTEM 1 - PERFORMANCE METRIC
    mean1      = system_one_metric['mean']
    mean2      = system_two_metric['mean']
    variance1  = system_one_metric['variance']
    variance2  = system_two_metric['variance']

    mean_diff  = mean2 - mean1

    # Pooled Variance Formula = (((n1 - 1) * variance system 1) + ((n2 - 1) * variance system 2)) / (n1 + n2 - 2)
    sp_squared = (((n1 - 1) * variance1) + ((n2 - 1) * variance2)) / df
    standard_of_error = math.sqrt(sp_squared) * math.sqrt((1/n1 + 1/n2))
    halfwidth  = t_value * standard_of_error
    
    return mean_diff - halfwidth, mean_diff + halfwidth, individual_confidence_level

def plot_line_average_response_time(config_results_without_transient):
    """
    Plots the mean average response time for each configuration as a line plot.

    :return: None
    """
    # get rt mean avg, low, high for each config
    rt_mean_avg  = [config['rt_mean']['mean'] for config in config_results_without_transient]
    rt_mean_low  = [config['rt_mean']['low']  for config in config_results_without_transient]
    rt_mean_high = [config['rt_mean']['high'] for config in config_results_without_transient]

    labels = [f"Config {i+1}" for i in range(len(config_results_without_transient))]
    
    plt.figure(figsize=(10, 6))
    plt.plot(labels, rt_mean_avg, label="Mean Average Response Time (w/o Transient)", marker='.', linewidth=2.0)
    
    plt.xlabel("Configuration #")
    plt.ylabel("Mean Average Response Time (ms)")
    plt.title("Mean Average Response Time per Configuration")
    plt.legend()

    plt.tight_layout()
    plt.show()

def plot_bar_throughput(config_results_without_transient):
    """
    Plots the mean throughput for each configuration as a line plot.

    :return: None
    """
    thpt_mean_avg  = [config['throughput']['mean'] for config in config_results_without_transient]
    thpt_mean_low  = [config['throughput']['low']  for config in config_results_without_transient]
    thpt_mean_high = [config['throughput']['high'] for config in config_results_without_transient]

    labels = [f"Config {i+1}" for i in range(len(config_results_without_transient))]
    
    plt.figure(figsize=(10, 6))
    plt.bar(labels, thpt_mean_avg, label="Mean Throughput (w/o Transient)")

    plt.xlabel("Configuration #")
    plt.ylabel("Mean Throughput (MBps)")
    plt.title("Mean Throughput per Configuration")
    plt.legend()

    plt.tight_layout()
    plt.show()

def main():
    NUM_CONFIGS       = 3                                   # 3 system configurations
    NUM_METRICS       = 7                                   # 7 metrics -> Avg Response Time, Throughput, 5 Server (Firewall,HTTP,SMTP,Database,Cloud) Utilizations
    NUM_COMPARISONS   = (NUM_CONFIGS - 1) * NUM_METRICS     # 14 comparisons (all metrics considered to be one family)
    NUM_RUNS          = 5                                   # number of simulation runs (independent) to observe transient and steady-state behavior
    BASE_CONFIG_INDEX = 0                                   # existing system configuration index

    WARM_UP = [5000, 5000, 5000]                            # identified through visual inspection of time-series plot of response times for each configuration 1,2,3, respectively

    config_results_without_transient = []                   # store final metric results for each configuration for ANOVA

    # Configurations:
    #    Configuration 1: 𝜆 = 400 MBps | 𝜇𝑓 = 800 MBps  | 𝜇𝑖 = 300 MBps (Default - existing simulation (current))
    #    Configuration 2: 𝜆 = 500 MBps | 𝜇𝑓 = 900 MBps  | 𝜇𝑖 = 400 MBps
    #    Configuration 3: 𝜆 = 600 MBps | 𝜇𝑓 = 1000 MBps | 𝜇𝑖 = 500 MBps

    # ---------------------------
    # A) Input Analysis:
    #    Only done for first configuration
    #    Plot histogram and QQ plot of inter-arrival times (Exponential)
    # ---------------------------
    random.seed(0) # for reproducibility
    _, _, _, _, _, _, inter_arrival_times = run_simulation(idx_config=0)

    compare_histogram_to_exponential(inter_arrival_times)
    plot_qq_exponential_fit(inter_arrival_times)


    for config_idx in range(NUM_CONFIGS):
        print(
            f"\n--- CONFIGURATION {config_idx + 1} - "
            f"𝜆 = {ARRIVAL_RATE_FIREWALL[config_idx] * DATA_SIZE} MBps | "
            f"𝜇𝑓 = {SERVICE_RATE_FIREWALL[config_idx] * DATA_SIZE} MBps | "
            f"𝜇𝑖 = {SERVICE_RATE_INTERNAL[config_idx] * DATA_SIZE} MBps ---")
    
        results_rt_mean, results_throughput, results_utilizations, response_time_series_all_runs = report_simulation_performance(NUM_RUNS, WARM_UP=WARM_UP[config_idx], idx_config=config_idx, include_transient=True)
    

        # ---------------------------
        # B) Visual Inspection:
        #    Plot each run's "running average of waiting times (system delay or response time)" in 1 plot
        # ---------------------------
        # plot running average of system response times (used to identify warm-up period)
        plot_response_time_series(response_time_series_all_runs, NUM_RUNS, idx_config=config_idx)

        ## Discussion (First Configuration)
        #   - From the plots of system response time, most runs show stabilization around 2,500 processed packets.
        #   - At packet index 5,000, the lines stabilize almost fully, indicating the system has reached steady-state.
        #   - Therefore, `run_simulation_remove_transient` will begin collecting performance metrics after 5,000 processed packets.

        ## Discussion (Second Configuration)
        #   - From the plots of system response time, most runs show stabilization around 2,500 processed packets.
        #   - At packet index 5,000, the lines stabilize almost fully, indicating the system has reached steady-state.
        #   - Hence, `run_simulation_remove_transient` will begin collecting performance metrics after 5,000 processed packets.

        ## Discussion (Third Configuration)
        #   - From the plots of system response time, most runs show stabilization around 2,500 processed packets.
        #   - At packet index 5,000, the lines stabilize almost fully, indicating the system has reached steady-state.
        #   - Hence, `run_simulation_remove_transient` will begin collecting performance metrics after 5,000 processed packets.

        # ---------------------------
        # C) Confidence Intervals for rt_mean (avg response time in system) & throughput (rate of processed packets over simulation run-time) over the 10 runs
        #    Includes the transient period
        # ---------------------------
        report_simulation_confidence_interval(results_rt_mean, results_throughput, results_utilizations, NUM_RUNS)

        # ---------------------------
        # D) Steady-state:
        #    Collect key metrics only after removing transient period
        # --------------------------- 
        results_rt_mean_no_transient, results_throughput_no_transient, results_utilizations_no_transient, _ = report_simulation_performance(NUM_RUNS, WARM_UP=WARM_UP[config_idx], idx_config=config_idx, include_transient=False) 

        # ---------------------------
        # E) Confidence Intervals for rt_mean (avg response time in system) & throughput (rate of processed packets over simulation run-time) over the 10 runs
        #    After removing the transient period
        # ---------------------------
        # Small sample (5 runs) => use t-distribution with df=4 => ~2.776 for 95%
        ci_results = report_simulation_confidence_interval(results_rt_mean_no_transient, results_throughput_no_transient, results_utilizations_no_transient, NUM_RUNS, include_transient=False)


        # store metrics
        config_results_without_transient.append({
            'rt_mean': {
                'results': results_rt_mean_no_transient, 
                'mean': np.mean(results_rt_mean_no_transient), 
                'variance': np.var(results_rt_mean_no_transient, ddof=1),
                'low': ci_results['rt_mean']['low'], 
                'high': ci_results['rt_mean']['high']
            },
            'throughput': {
                'results': results_throughput_no_transient, 
                'mean': np.mean(results_throughput_no_transient), 
                'variance': np.var(results_throughput_no_transient, ddof=1),
                'low': ci_results['throughput']['low'], 
                'high': ci_results['throughput']['high']
            },
            'utilization': {
                server: {
                    'results': utilizations, 
                    'mean': np.mean(utilizations), 
                    'variance': np.var(utilizations, ddof=1),
                    'low': ci_results['utilization'][server]['low'], 
                    'high': ci_results['utilization'][server]['high']
                }
                for server, utilizations in results_utilizations_no_transient.items()
            }
        })
    
    # ---------------------------
    # F) Comparison of configurations (ANOVA)
    #    We will be using the Bonferroni Approach applied within the context of comparison to an existing system
    #    We will assume pooled variance σ1 ** 2 = σ2 ** 2 
    #    Configurations 2 and 3 will be compared relative to Configuration 1 so θ2 - θ1, θ3 - θ1
    # ---------------------------
    for b in range(1, NUM_CONFIGS):
        print(
            f"\n--- 95% CONFIDENCE (FAMILY-WISE) INTERVALS (S{b+1} - S{BASE_CONFIG_INDEX+1}) ---")
        
        # Compare avg response times
        rt_interval_low, rt_interval_high, rt_confidence = bonferroni_approach_comparison(
            config_results_without_transient[BASE_CONFIG_INDEX]['rt_mean'], 
            NUM_RUNS, 
            config_results_without_transient[b]['rt_mean'], 
            NUM_RUNS, 
            NUM_COMPARISONS
        )

        print(
            f"Response Time {(rt_confidence * 100):.1f}% CI: ({rt_interval_low:.8f}, {rt_interval_high:.8f})"
        )
        if rt_interval_low < 0 and rt_interval_high < 0:
            print(f"Response Time: Both values are negative => System {b+1} is better (lower response times)\n")
        elif rt_interval_low > 0 and rt_interval_high > 0:
            print(f"Response Time: Both values are positive => System {BASE_CONFIG_INDEX+1} is better (lower response times)\n")
        else:
            print(f"Response Time: No statistically significant difference\n")

        # Compare throughput
        thpt_interval_low, thpt_interval_high, thpt_confidence = bonferroni_approach_comparison(
            config_results_without_transient[BASE_CONFIG_INDEX]['throughput'], 
            NUM_RUNS, 
            config_results_without_transient[b]['throughput'], 
            NUM_RUNS, 
            NUM_COMPARISONS
        )

        print(
            f"Throughput {(thpt_confidence*100):.1f}% CI: ({thpt_interval_low:.4f}, {thpt_interval_high:.4f})"
        )
        if thpt_interval_low < 0 and thpt_interval_high < 0:
            print(f"Throughput: Both values are negative => System {BASE_CONFIG_INDEX+1} is better (higher throughput)\n")
        elif thpt_interval_low > 0 and thpt_interval_high > 0:
            print(f"Throughput: Both values are positive => System {b+1} is better (higher throughput)\n")
        else:
            print("Throughput: No statistically significant difference\n")


        # Compare server utilizations
        for server in ServerType:
            util_interval_low, util_interval_high, util_confidence = bonferroni_approach_comparison(
                config_results_without_transient[BASE_CONFIG_INDEX]['utilization'][server], 
                NUM_RUNS, 
                config_results_without_transient[b]['utilization'][server], 
                NUM_RUNS, 
                NUM_COMPARISONS
            )

            print(
                f"{server.name} Utilization {(util_confidence*100):.1f}% CI: ({util_interval_low:.4f}, {util_interval_high:.4f})"
            )
            if util_interval_low < 0 and util_interval_high < 0:
                print(f"{server.name} Utilization: Both values are negative => System {BASE_CONFIG_INDEX+1} is better (higher utilization)\n")
            elif util_interval_low > 0 and util_interval_high > 0:
                print(f"{server.name} Utilization: Both values are positive => System {b+1} is better (higher utilization)\n")
            else:
                print(f"{server.name} Utilization: No statistically significant difference\n")

    # Plot histograms/line graphs for comparison
    plot_bar_throughput(config_results_without_transient)
    plot_line_average_response_time(config_results_without_transient)

if __name__ == "__main__":
    main()