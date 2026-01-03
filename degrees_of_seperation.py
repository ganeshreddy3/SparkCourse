from pyspark import SparkConf, SparkContext

# Spark setup
conf = SparkConf().setMaster("local[*]").setAppName("degreesOfSeparation")
sc = SparkContext(conf=conf)

# Start and target characters
startCharacterID = 5306  # Spider-Man
targetCharacterID = 14   # ADAM 3,031

# Accumulator to track hits
hitCounter = sc.accumulator(0)

# Convert line to BFS node
def convertToBFS(line):
    fields = line.split()
    heroID = int(fields[0])
    connections = [int(x) for x in fields[1:]]
    color = "WHITE"
    distance = 9999
    if heroID == startCharacterID:
        color = "GRAY"
        distance = 0
    return (heroID, (connections, distance, color))

# Create starting RDD
def createStartingRdd():
    inputFile = sc.textFile(r"file:///C:/SparkCourse/marvel-graph.txt")
    return inputFile.map(convertToBFS)

# BFS map step
def bfsMap(node):
    characterID, (connections, distance, color) = node
    results = []

    if color == "GRAY":
        for connection in connections:
            newDistance = distance + 1
            newColor = "GRAY"
            if connection == targetCharacterID:
                hitCounter.add(1)
            results.append((connection, ([], newDistance, newColor)))
        color = "BLACK"

    results.append((characterID, (connections, distance, color)))
    return results

# BFS reduce step
def bfsReduce(data1, data2):
    edges1, distance1, color1 = data1
    edges2, distance2, color2 = data2

    # Combine edges
    edges = edges1 if len(edges1) > 0 else edges2

    # Minimum distance
    distance = min(distance1, distance2)

    # Determine color priority WHITE < GRAY < BLACK
    colorPriority = {"WHITE": 0, "GRAY": 1, "BLACK": 2}
    color = color1 if colorPriority[color1] > colorPriority[color2] else color2

    return (edges, distance, color)

# Initialize RDD
iterationRdd = createStartingRdd()

# Run BFS iterations
for iteration in range(10):
    print(f"Running BFS iteration #{iteration + 1}")
    mapped = iterationRdd.flatMap(bfsMap)
    count = mapped.count()
    print(f"Processing {count} values.")

    if hitCounter.value > 0:
        print(f"Hit the target character! From {hitCounter.value} different direction(s).")
        break

    iterationRdd = mapped.reduceByKey(bfsReduce)

sc.stop()
