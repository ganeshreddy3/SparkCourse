from pyspark.sql import SparkSession
from pyspark.sql import functions as func
from pyspark.sql.types import StructType, StructField, StringType, IntegerType

# Initialize Spark session
spark = SparkSession.builder.appName("ONECONNECTIONSUPERHERO").getOrCreate()

# Define schema for names file
schema = StructType([
    StructField("id", IntegerType(), True),
    StructField("name", StringType(), True)
])

# Load the superhero names
names = spark.read.schema(schema).option("sep", " ").csv(r"C:\SparkCourse\marvel-names.txt")

# Load the graph data (connections)
lines = spark.read.text(r"C:\SparkCourse\marvel-graph.txt")

# Count the number of connections for each superhero
connections = lines.withColumn("id", func.split(func.col("value"), " ")[0]) \
                   .withColumn("connections", func.size(func.split(func.col("value"), " ")) - 1) \
                   .groupBy("id") \
                   .agg(func.sum("connections").alias("connections"))

# Filter superheroes with exactly one connection
oneConnection = connections.filter(func.col("connections") == 1)

# Join with names to get superhero names
oneConnectionNames = oneConnection.join(names, oneConnection.id == names.id).select("name", "connections")

# Collect and print results with 10 new lines before and after
result = oneConnectionNames.collect()

print("\n" * 10)
for row in result:
    print(f"{row['name']} has {row['connections']} connection(s).")
print("\n" * 10)

# Stop Spark
spark.stop()
