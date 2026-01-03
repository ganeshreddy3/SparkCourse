from pyspark.sql import SparkSession
from pyspark.sql import functions as funs
from pyspark.sql.types import StructType, StructField, IntegerType, LongType
spark = SparkSession.builder.appName("Popular").getOrCreate()

schema = StructType([\
    StructField("userID", IntegerType(), True),\
    StructField("movieID", IntegerType(), True),\
    StructField("rating", IntegerType(), True),\
    StructField("timestamp", LongType(), True)])

moviesDF = spark.read.option("sep", "\t").schema(schema).csv("file:///SparkCourse/ml-100k/u.data")

topMovieIDs = moviesDF.groupBy("movieID").count().orderBy(funs.desc("count"))

topMovieIDs.show()

spark.stop()