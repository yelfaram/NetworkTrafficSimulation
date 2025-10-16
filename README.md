# Network Traffic Simulation Documentation

## Event-Scheduling Approach

- **Discrete-Event Simulation**:
  Uses a priority queue (min-heap) to process events in chronological order
- **Event Types**:
  - `ARRIVAL_FIREWALL`: Packet arrival at the firewall
  - `START_SERVICE_FIREWALL`: Start of packet servicing at firewall
  - `DEPARTURE_FIREWALL`: Packet departure from firewall (triggers arrival to internal server)
  - `ARRIVAL_INTERNAL`: Packet arrival at one of the internal servers (HTTP, SMTP, Database, Cloud Storage)
  - `START_SERVICE_INTERNAL`: Start of packet servicing at internal server
  - `DEPARTURE_INTERNAL`: Packet departure from internal server (system exit)
- **Event Flow**:
  1. Packet arrives at firewall node at a _Poisson_ rate from an **external** network
  2. Firewall services packet at an _exponential_ rate
  3. Processed packet is routed to an internal server _probabilitistically_
  4. Internal server services packet at an _exponential_ rate
  5. Processed packet departs from system

## Queue Data Structures

- **Firewall/Internal Server Queues**:
  - Implemented as _lists_ (`queue = []`)
  - Follows _FIFO_ queue discipline
  - Has _infinite_ capacity (no packet loss)
- **Future Event List (FEL)**
  - _Min-heap_ where `event_time` is prioritized

## Assumptions

- **Packet size**: `1 KB` (1 KB = 0.001 MB)
- **Arrival Rate of Firewall (𝜆)**: `400 MB per second`
- **Service Rate of Firewall (𝜇)**: `800 MB per second`
- **Service Rate of Internal (𝜇)**: `300 MB per second`
- **Routing Probabilities**:
  - HTTP: 40%
  - SMTP: 30%
  - Database: 20%
  - Cloud Storage: 10%
- **Termination Condition**: `1 GB` (1,000,000 KB)
- **Open Network** (infinite calling population)

## Performance Metrics

- **Average Delay/Response Time**: time from arrival to final departure
- **Throughput**: total packets served / total simulation time
- **Server Utilization**: fraction of time a server is busy

## How to Modify Parameters

- Go to section `STEP 2: SIMULATION PARAMETERS` in the code
- The parameters are initalized with the following values:
  ```
  DATA_SIZE = 0.001
  ARRIVAL_RATE_FIREWALL = 400 / DATA_SIZE   # 400,000 packets per second
  SERVICE_RATE_FIREWALL = 800 / DATA_SIZE   # 800,000 packets per second
  SERVICE_RATE_INTERNAL = 300 / DATA_SIZE   # 300,000 packets per second
  M = 1_000_000                             # 1 GB = 1,000,000 packets
  ```

## Simulation Output

```
Simulation ended at the completion of service for the 1000000-th packet.
Total time elapsed: [seconds]
Number of completed processing times accumulated (np): 1000000.0
Average response time: [seconds]
Throughput: [packets/second]
Server 'Firewall' utilization: [%]
Server 'HTTP' utilization: [%]
Server 'SMTP' utilization: [%]
Server 'Database' utilization: [%]
Server 'CloudStorage' utilization: [%]
```
