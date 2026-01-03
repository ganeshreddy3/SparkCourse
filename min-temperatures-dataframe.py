from pyspark.sql import SparkSession
from pyspark.sql import functions as func
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, FloatType

# Create Spark session
spark = SparkSession.builder.appName("SparkSQL").getOrCreate()

# Define schema correctly
schema = StructType([
    StructField("stationID", StringType(), True),
    StructField("date", IntegerType(), True),
    StructField("measure_type", StringType(), True),
    StructField("temperature", FloatType(), True)
])

# Read CSV with schema
df = spark.read.schema(schema).csv("file:///SparkCourse/1800.csv")
df.printSchema()

# Filter only minimum temperature records
minTemps = df.filter(df.measure_type == "TMIN")

# Select only stationID and temperature columns
stationTemps = minTemps.select("stationID", "temperature")

# Group by station and get minimum temperature
minTempsByStation = stationTemps.groupBy("stationID").min("temperature")
minTempsByStation.show()

# Convert temperature from tenths of degrees C to degrees C and round
minTempsByStationF = minTempsByStation.withColumn(
    "temperature",
    func.round(func.col("min(temperature)") * 0.1, 2)
)

# Show final result
minTempsByStationF.show()

spark.stop()