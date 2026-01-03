from pyspark.sql import SparkSession
# from pyspark.sql import functions as func
from pyspark.sql.types import StructType, StructField, IntegerType, FloatType

spark = SparkSession.builder.appName("SparkSQL").getOrCreate()

schema = StructType([
    StructField("customerID", IntegerType(), True),
    StructField("productID", IntegerType(), True),
    StructField("amount", FloatType(), True)
])

df = spark.read.schema(schema).csv("file:///SparkCourse/customer-orders.csv")
df.printSchema()

df.groupBy("customerID").sum("amount").sort("sum(amount)").show()
spark.stop()