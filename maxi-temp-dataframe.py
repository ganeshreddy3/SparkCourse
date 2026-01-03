from pyspark.sql import SparkSession
from pyspark.sql import functions as func
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, FloatType

# Create Spark session
spark = SparkSession.builder.appName("SparkSQL").getOrCreate()

# Define schema
schema = StructType([
    StructField("stationID", StringType(), True),
    StructField("date", IntegerType(), True),
    StructField("measure_type", StringType(), True),
    StructField("temperature", FloatType(), True)
])

# Read CSV with schema
df = spark.read.schema(schema).csv("file:///SparkCourse/1800.csv")
df.printSchema()

# Filter only maximum temperature records
maxTemps = df.filter(df.measure_type == "TMAX")

# Select only stationID and temperature columns
stationTemps = maxTemps.select("stationID", "temperature")

# Group by station and get maximum temperature
maxTempsByStation = stationTemps.groupBy("stationID").max("temperature")
maxTempsByStation.show()

# Convert max temperature from tenths of degrees C to degrees C and round
maxTempsByStationF = maxTempsByStation.withColumn(
    "max_temperature_C",
    func.round(func.col("max(temperature)") * 0.1, 2)
).select("stationID", "max_temperature_C")  # only keep stationID and converted column

# Show final result
maxTempsByStationF.show()

# Stop Spark session
spark.stop()