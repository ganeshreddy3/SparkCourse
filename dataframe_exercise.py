from pyspark.sql import SparkSession

from pyspark.sql import functions as func 
spark = SparkSession.builder.appName("SparkSQL").getOrCreate()

people = spark.read.option("header", "true").option("inferSchema", "true")\
    .csv("file:///SparkCourse/fakefriends-header.csv")

people.select("age").show()

people.groupBy("age").avg("friends").show()

people.groupBy("age").avg("friends").sort("age").show()

people.groupBy("age").agg(func.round(func.avg("friends"), 2)).sort("age").show()

people.groupBy("age").agg(func.round(func.avg("friends"),2).alias("friends_avg")).sort("friends_avg").show()

spark.stop()