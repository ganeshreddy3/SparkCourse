from pyspark.sql import SparkSession

spark = SparkSession.builder.appName('SparkSQL').getOrCreate()

people = spark.read.option("header", "true").option("inferSchema", "true")\
    .csv("file:///SparkCourse/fakefriends-header.csv")

print("Here is our inferred schema:")
people.printSchema()

print("Let's Display the name column")
people.select("name").show(500)

print("Filtering the DataFrame")
people.filter(people.age < 21).show()

print("Group By age")
people.groupBy("age").count().show()

print("Make everyone 10 years older:")
people.select(people.name, people.age+10).show()
count = people.count()
print("The total count of people is :", count)
spark.stop()