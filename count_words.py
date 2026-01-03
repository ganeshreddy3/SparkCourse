from pyspark import SparkConf, SparkContext
import string

conf = SparkConf().setMaster("local").setAppName("WordCount")
sc = SparkContext(conf=conf)

input_rdd = sc.textFile("book.txt")
words = input_rdd.flatMap(lambda line: line.split())
def clean_word(word):
    word = word.encode('ascii', 'ignore').decode('ascii')
    word = word.translate(str.maketrans('', '', string.punctuation))  
    return word.lower()
cleaned_words = words.map(clean_word).filter(lambda w: w != '')
wordCounts = cleaned_words.countByValue()
for word, count in wordCounts.items():
    print(word, count)
sc.stop()