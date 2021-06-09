if [ "125M" == "$1" ]
then
    source tasks_kogpt/_args_gpt3_125M.sh
elif [ "1B" == "$1" ]
then
    source tasks_kogpt/_args_gpt3_1B.sh
elif [ "8B" == "$1" ]
then
    source tasks_kogpt/_args_gpt3_8B.sh
else
    echo "No argument of model size. e.g. '125M', '1B', '8B' "
    return 1
fi
return 0
