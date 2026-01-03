from pyspark import SparkConf, SparkContext

conf = SparkConf().setMaster("local").setAppName("AmountSpant")
sc = SparkContext(conf=conf)


def parseLine(line):
    fields = line.split(',')
    return (int(fields[0]),float(fields[2]))
lines = sc.textFile("file:///SparkCourse/customer-orders.csv")
rdd = lines.map(parseLine)
totalByCustomer = rdd.reduceByKey(lambda x, y: x + y)
results = totalByCustomer.collect()
sortedResults = totalByCustomer.sortBy(lambda x: x[1], ascending=True)
for customer, amount in sortedResults.collect():
    print(f"Customer {customer} spent {amount}")
    