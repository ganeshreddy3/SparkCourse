from pyspark import SparkConf, SparkContext

# Spark setup
conf = SparkConf().setMaster("local[*]").setAppName("MostPopularMovieDetails")
sc = SparkContext(conf=conf)

# Load ratings data
lines = sc.textFile("file:///SparkCourse/ml-100k/u.data")

# Extract movie IDs and count
movie_ids = lines.map(lambda x: x.split()[1])
movie_counts = movie_ids.map(lambda x: (x, 1)).reduceByKey(lambda a, b: a + b)

# Find most popular movie ID
most_popular = movie_counts.reduce(lambda a, b: a if a[1] > b[1] else b)
most_popular_id = most_popular[0]
rating_count = most_popular[1]

# Load movie details
movies = sc.textFile("file:///SparkCourse/ml-100k/u.item")

# Parse movie info: movieID -> full info
movies_parsed = movies.map(lambda x: x.split("|")).map(lambda x: (x[0], x))

# Get details of the most popular movie
popular_movie_info = movies_parsed.lookup(most_popular_id)[0]  # returns list, take first

# Display
print(f"Most popular movie ID: {most_popular_id}, Number of ratings: {rating_count}")
print("Movie Details:")
print(f"Title: {popular_movie_info[1]}")
print(f"Release Date: {popular_movie_info[2]}")
print(f"IMDb URL: {popular_movie_info[4]}")
print(f"Genres (flags): {popular_movie_info[5:]}")  # 19 genre flags
